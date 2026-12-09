"""Controlled utterance-level CAN/OBS/ERR CTC learner adaptation.
L2-ARCTIC CC BY-NC research only. Fully known annotated utterances;
unknown phones are excluded, not mislabeled. No raw/audio/weights exported.
OBS decoding is unconstrained by the expected prompt. CAN and ERR are
auxiliary training tasks; no inference-time gold alignment.
"""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,norm
from full_l2_target_experts import tree,sha_file
PIN="132c3327b3150dc081f14035e1d31adb6db5074a"
# Labels 1..39 are phone ids; 0 is CTC blank.
# ERR tokens are type x phone: clean, substitution (perceived), deletion
# (expected), insertion (perceived); a separate sequence, not OBS labels.
GROUPS=["AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW","B D G JH L M N NG R V W Y Z ZH DH","P B T D K G","F V TH DH S Z SH ZH HH","M N NG","CH JH","IY IH EY EH AE Y","UW UH OW AO W"]
ATTR=torch.tensor([[p in g.split() for g in GROUPS] for p in PHONES],dtype=torch.float32)
def labels(gold,auto):
    ref=[];obs=[];err=[];slots=[];gaps=[[]];aux=[]
    for _,e,y,k,l,h in gold:
        if k=="unknown":return None
        if k=="insertion":
            if y<0:return None
            obs.append(y+1);err.append(118+y);gaps[-1].append(y+1)
        else:
            if e<0 or k not in ("none","substitution","deletion"):return None
            ref.append(e+1);gaps.append([])
            if k=="deletion":
                slots.append(0);err.append(79+e)
            else:
                if y<0:return None
                obs.append(y+1);slots.append(y+1);err.append((1 if k=="none" else 40)+y)
                if h-l>=.02:aux.append((l,h,y))
    if [r[1]+1 for r in auto]!=ref or not ref or not obs:return None
    return ref,obs,err,slots,gaps,aux
def collect(root,cap):
    data=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        rows=[]
        for g,a,w in clips:
            audit["scanned"]+=1
            gold=parse(g.read_text(encoding="utf-8-sig"));auto=parse(a.read_text(encoding="utf-8-sig"))
            lab=labels(gold,auto)
            if lab is None:audit["unknown_or_mismatch"]+=1;continue
            digest=sha_file(w)
            if digest in seen:
                if seen[digest]!=sp:raise ValueError("cross-speaker audio duplicate")
                continue
            seen[digest]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768.
            if sr!=16000:x=resample_poly(x,16000,sr)
            if not .5<=len(x)/16000<=10 or not np.isfinite(x).all() or x.std()<1e-4:continue
            x=(x-x.mean())/max(x.std(),1e-5)
            if max(map(len,lab[:3]))*2>=len(x)//320:continue
            key=hashlib.sha256(("sequence-ctc-v1:"+digest).encode()).digest()
            rows.append((key,sp,x,*lab))
        rows.sort(key=lambda z:z[0]);data.extend(rows[:cap])
        print("SEQ_BANK_PROGRESS",json.dumps(dict(speakers=len({r[1] for r in data}),clips=len(data),scanned=audit["scanned"])),flush=True)
    parts={k:[r for r in data if SPLIT[r[1]]==k] for k in ("fit","cal","dev")}
    assert all(len(v)>=24 for v in parts.values())
    print("SEQ_BANK",json.dumps(dict(audit=audit,scope="fully annotated and canonical-matched subset; development reuse; no unknowns treated as correct",splits={k:dict(clips=len(v),speakers=len({r[1] for r in v}),sub=sum(sum(a!=b and b!=0 for a,b in zip(r[3],r[6])) for r in v),deletion=sum(r[6].count(0) for r in v),insertion=sum(sum(map(len,r[7])) for r in v)) for k,v in parts.items()})),flush=True)
    return parts
class Model(nn.Module):
    def __init__(self,folder,mode):
        super().__init__()
        m=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True)
        self.enc=m.hubert
        vocab=json.load(open(folder+"/vocab.json"));ids={}
        for k,v in vocab.items():
            q=norm(k)
            if q in IDX:
                assert q not in ids
                ids[q]=v
        assert set(ids)==set(PHONES)
        ix=torch.tensor([m.config.pad_token_id]+[ids[p] for p in PHONES])
        self.obs=nn.Linear(m.config.hidden_size,40);self.can=nn.Linear(m.config.hidden_size,40)
        self.err=nn.Linear(m.config.hidden_size,157);self.attr=nn.Linear(m.config.hidden_size,len(GROUPS))
        with torch.no_grad():
            for head in (self.obs,self.can):
                head.weight.copy_(m.lm_head.weight[ix]);head.bias.copy_(m.lm_head.bias[ix])
        for p in self.enc.parameters():p.requires_grad=False
        for layer in self.enc.encoder.layers[-2:]:
            for p in layer.parameters():p.requires_grad=True
        self.enc.eval()
        self.mode=mode
        self.stride=1;self.rec=1
        for k,s in zip(m.config.conv_kernel,m.config.conv_stride):self.rec+=(k-1)*self.stride;self.stride*=s
    def forward(self,x,mask):
        z=self.enc(x,attention_mask=mask).last_hidden_state
        return self.obs(z),self.can(z),self.err(z),self.attr(z)
    def lengths(self,lens):
        return (lens-self.rec)//self.stride+1
def batch(rows):
    lengths=torch.tensor([len(r[2]) for r in rows]);n=int(lengths.max())
    x=torch.zeros((len(rows),n));mask=torch.arange(n)[None,:]<lengths[:,None]
    for i,r in enumerate(rows):x[i,:lengths[i]]=torch.from_numpy(r[2])
    return x,mask.long(),lengths
def ctc(logits,lens,seqs):
    target=torch.tensor([p for s in seqs for p in s],dtype=torch.long)
    lengths=torch.tensor([len(s) for s in seqs],dtype=torch.long)
    assert all(len(s)+sum(a==b for a,b in zip(s,s[1:]))<=int(t) for s,t in zip(seqs,lens))
    return F.ctc_loss(logits.log_softmax(-1).transpose(0,1),target,lens,lengths,blank=0,reduction="mean",zero_infinity=False)
def greedy(lp):
    seq=lp.argmax(-1).tolist();return [v for i,v in enumerate(seq) if v and (i==0 or v!=seq[i-1])]
def dp(a,b):
    t=np.zeros((len(a)+1,len(b)+1),int);t[:,0]=np.arange(len(a)+1);t[0]=np.arange(len(b)+1)
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):t[i,j]=min(t[i-1,j]+1,t[i,j-1]+1,t[i-1,j-1]+int(x!=y))
    return t
def consensus(a,b):
    f=dp(a,b);r=dp(a[::-1],b[::-1]);n=len(a);m=len(b);best=f[n,m]
    slots=[];gaps=[]
    for i in range(n):
        opts=set()
        for j in range(m+1):
            if f[i,j]+1+r[n-i-1,m-j]==best:opts.add(0)
            if j<m and f[i,j]+int(a[i]!=b[j])+r[n-i-1,m-j-1]==best:opts.add(b[j])
        slots.append(next(iter(opts)) if len(opts)==1 else None)
    # An internal gap is identifiable only if all optimal paths agree
    # on its inserted phone sequence. Enumerate possible consecutive
    # insertion runs with feasible non-insertion entry/exit transitions.
    for i in range(n+1):
        opts=set()
        for j in range(m+1):
            entry=(i==0 and j==0) or (i>0 and f[i-1,j]+1==f[i,j]) or (i>0 and j>0 and f[i-1,j-1]+int(a[i-1]!=b[j-1])==f[i,j])
            if not entry:continue
            for k in range(j,min(m,j+8)+1):
                exitok=(i==n and k==m) or (i<n and f[i,j]+k-j+1+r[n-i-1,m-k]==best) or (i<n and k<m and f[i,j]+k-j+int(a[i]!=b[k])+r[n-i-1,m-k-1]==best)
                if exitok and f[i,j]+k-j+r[n-i,m-k]==best:opts.add(tuple(b[j:k]))
                if len(opts)>1:break
            if len(opts)>1:break
        gaps.append(next(iter(opts)) if len(opts)==1 else None)
    return slots,gaps,int(best)
def selftest():
    s,g,_=consensus([1,2],[1,3,2]);assert s==[1,2] and g[1]==(3,)
    s,g,_=consensus([1,1],[1]);assert s==[None,None]
    assert greedy(torch.tensor([[5.,0],[0,5],[0,5],[5,0],[0,5]]))==[1,1]
def evaluate(net,rows):
    counts={k:collections.Counter() for k in ("sub","del","ins")};per=0;phones=0
    net.eval()
    with torch.inference_mode():
        for st in range(0,len(rows),4):
            rr=rows[st:st+4];x,mask,l=batch(rr);o,_,_,_=net(x,mask)
            for i,r in enumerate(rr):
                ref,obs,_,truth,gold_gaps=r[3:8]
                hyp=greedy(o[i,:net.lengths(l)[i]])
                per+=int(dp(obs,hyp)[-1,-1]);phones+=len(obs)
                pred,gaps,_=consensus(ref,hyp)
                for e,y,p in zip(ref,truth,pred):
                    for k,t,a in (("sub",y not in (0,e),p not in (None,0,e)),("del",y==0,p==0)):
                        c=counts[k];c["events"]+=t;c["negatives"]+=not t
                        hit=t and a and p==y
                        c["tp"]+=hit;c["fp"]+=a and not hit;c["fn"]+=t and not hit;c["negative_fp"]+=a and not t
                for truth,pred in zip(gold_gaps,gaps):
                    if len(truth)>1:continue
                    t=bool(truth);a=pred is not None and len(pred)>0
                    c=counts["ins"];c["events"]+=t;c["negatives"]+=not t
                    hit=t and a and tuple(truth)==pred
                    c["tp"]+=hit;c["fp"]+=a and not hit;c["fn"]+=t and not hit;c["negative_fp"]+=a and not t
    out={}
    for k,c in counts.items():
        out[k]=dict(c,precision=c["tp"]/(c["tp"]+c["fp"]) if c["tp"]+c["fp"] else None,recall=c["tp"]/c["events"] if c["events"] else None,negative_far=c["negative_fp"]/max(1,c["negatives"]))
    return dict(observed_phone_error_rate=per/max(1,phones),events=out,scope="raw greedy development, ambiguous alignment abstains, single-insertion gaps only; not calibrated",release_approved=False)
def run(folder,parts,mode,epochs):
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Model(folder,mode);opt=torch.optim.AdamW([{"params":[p for p in net.enc.parameters() if p.requires_grad],"lr":2e-5},{"params":list(net.obs.parameters())+list(net.can.parameters())+list(net.err.parameters())+list(net.attr.parameters()),"lr":3e-4}])
    rows=parts["fit"]
    for ep in range(epochs):
        net.train();net.enc.eval();losses=[];steps=0
        for ix in np.array_split(rng.permutation(len(rows)),math.ceil(len(rows)/4)):
            rr=[rows[i] for i in ix];x,mask,l=batch(rr);o,c,e,a=net(x,mask);lens=net.lengths(l)
            loss=ctc(o,lens,[r[4] for r in rr])
            if mode!="obs":loss=loss+.3*ctc(c,lens,[r[3] for r in rr])
            if mode in ("can_obs_err","attributes"):loss=loss+.3*ctc(e,lens,[r[5] for r in rr])
            if mode=="attributes":
                logits=[];target=[]
                for i,r in enumerate(rr):
                    for lo,hi,y in r[8]:
                        center=int(round(((lo+hi)/2*16000-(net.rec-1)/2)/net.stride))
                        if 0<=center<lens[i]:
                            logits.append(a[i,center]);target.append(ATTR[y])
                if logits:loss=loss+.2*F.binary_cross_entropy_with_logits(torch.stack(logits),torch.stack(target))
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();losses.append(float(loss.detach()));steps+=1
        print("SEQ_EPOCH",json.dumps(dict(arm=mode,epoch=ep+1,steps=steps,loss=float(np.mean(losses)))),flush=True)
    for k in ("cal","dev"):
        print("SEQ_RESULT",json.dumps(dict(arm=mode,split=k,**evaluate(net,parts[k]))),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--mode",choices=["obs","can_obs","can_obs_err","attributes"],required=True);p.add_argument("--cap",type=int,default=36);p.add_argument("--epochs",type=int,default=2);a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    data=collect(a.work,a.cap)
    folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision=PIN,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    run(folder,data,a.mode,a.epochs)
if __name__=="__main__":main()
