"""Controlled late-layer adaptation and mixed-boundary contrastive training; CC BY-NC L2-ARCTIC research only.
Human perceived phones, natural dev prevalence, existing speaker partitions.
No recordings, features, checkpoints or row-level predictions exported.
"""
import argparse,collections,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score
from transformers import AutoModelForCTC,AutoFeatureExtractor
from huggingface_hub import snapshot_download
from learner_boundary_experts import PHONES,IDX,SPLIT,parse
from full_l2_target_experts import tree,sha_file
PIN="132c3327b3150dc081f14035e1d31adb6db5074a"
ATTR_GROUPS=["AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW","B D G JH L M N NG R V W Y Z ZH DH","P B T D K G","F V TH DH S Z SH ZH HH","M N NG","CH JH","IY IH EY EH AE Y","UW UH OW AO W"]
ATTR=torch.tensor([[p in set(g.split()) for g in ATTR_GROUPS] for p in PHONES],dtype=torch.float32)
L=7680
def crop(x,lo,hi):
    center=int(round((lo+hi)*8000));st=center-L//2
    start=max(0,st);end=min(len(x),st+L)
    out=np.zeros(L,np.float32)
    out[start-st:end-st]=x[start:end]
    out=(out-out.mean())/max(out.std(),1e-5)
    # Approximate half-width of target segment, clipped to center 180ms.
    half=min(.09,max(.012,(hi-lo)/2))
    return out,half
def collect(root):
    bank=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        rows=[]
        for g,a,w in clips:
            gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"];auto=parse(a.read_text(encoding="utf-8-sig"))
            audit["clips_scanned"]+=1
            if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:audit["sequence_mismatch"]+=1;continue
            h=sha_file(w)
            if h in seen:
                if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
                continue
            seen[h]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768
            if sr!=16000:x=resample_poly(x,16000,sr)
            dur=len(x)/16000
            if not .5<=dur<=15 or not np.isfinite(x).all():continue
            for j,(r,t) in enumerate(zip(gold,auto)):
                _,e,y,k,lo,hi=r;al,ah=t[4:]
                if e<0 or y<0 or k not in ("none","substitution"):continue
                if not (0<=lo<hi<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(hi-lo,ah-al)>=.02):continue
                l,h2=(lo,min(hi,dur)) if SPLIT[sp]=="fit" and int(h[:8],16)%2==0 else (al,min(ah,dur))
                # Keep deterministic lowest hash priorities, not a random prefix of speakers.
                key=hashlib.sha256(("adapt-v1:"+h+":"+str(j)).encode()).digest()
                audio,half=crop(x,l,h2)
                rows.append((key,e,y,half,audio))
        rows.sort(key=lambda r:r[0])
        if SPLIT[sp]=="fit":
            rows=[r for r in rows if r[1]==r[2]][:540]+[r for r in rows if r[1]!=r[2]][:320]
        else:rows=rows[:700]
        assert rows
        bank.extend((sp,*r[1:]) for r in rows)
        print("ADAPT_PROGRESS",json.dumps(dict(speakers=len(set(r[0] for r in bank)),positions=len(bank),clips_scanned=audit["clips_scanned"])),flush=True)
    S=np.array([r[0] for r in bank]);E=np.array([r[1] for r in bank]);Y=np.array([r[2] for r in bank]);H=np.array([r[3] for r in bank],dtype="f");X=np.stack([r[4] for r in bank])
    split=np.array([SPLIT[s] for s in S]);parts=[np.flatnonzero(split==k) for k in ("fit","cal","dev")]
    assert all((E[i]!=Y[i]).sum()>=20 for i in parts)
    print("ADAPT_BANK",json.dumps(dict(positions=list(map(len,parts)),errors=[int((E[i]!=Y[i]).sum()) for i in parts],speakers=[len(set(S[i])) for i in parts],audit=audit,scope="fit enriched; cal/dev natural deterministic per-speaker sample; reused dev")),flush=True)
    return X,H,E,Y,S,parts
class LoRA(nn.Module):
    def __init__(self,base,rank=4):
        super().__init__();self.base=base;self.a=nn.Linear(base.in_features,rank,bias=False);self.b=nn.Linear(rank,base.out_features,bias=False)
        nn.init.normal_(self.a.weight,std=.02);nn.init.zeros_(self.b.weight)
    def forward(self,x):return self.base(x)+self.b(self.a(x))*2.
class Net(nn.Module):
    def __init__(self,folder,mode):
        super().__init__()
        model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True)
        self.enc=model.hubert;self.mode=mode
        for p in self.enc.parameters():p.requires_grad=False
        if mode.startswith("last"):
            n=int(mode[-1])
            for layer in self.enc.encoder.layers[-n:]:
                for p in layer.parameters():p.requires_grad=True
        if mode=="lora":
            for layer in self.enc.encoder.layers[-4:]:
                for name in ("q_proj","v_proj"):
                    setattr(layer.attention,name,LoRA(getattr(layer.attention,name)))
        d=model.config.hidden_size
        self.obs=nn.Linear(d,39);self.err=nn.Sequential(nn.Linear(d+39,128),nn.GELU(),nn.Linear(128,1));self.attr=nn.Linear(d,len(ATTR_GROUPS));self.proj=nn.Linear(d,128)
        self.stride=1;self.rec=1
        for k,s in zip(model.config.conv_kernel,model.config.conv_stride):self.rec+=(k-1)*self.stride;self.stride*=s
        self.enc.eval()
    def forward(self,x,half,e):
        # Frozen feature extractor and disabled stochastic layer-drop; gradients
        # flow through only trainable late layers/adapters.
        h=self.enc(x).last_hidden_state
        t=(torch.arange(h.shape[1],device=x.device)*self.stride+(self.rec-1)/2)/16000
        delta=(t-L/32000).abs()
        mask=delta[None,:]<=half[:,None]
        mask[:,int(delta.argmin())]=True
        z=(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
        return self.obs(z),self.err(torch.cat([z,F.one_hot(e,39).float()],1)).squeeze(1),self.attr(z),F.normalize(self.proj(z),dim=1)
def scores(net,X,H,E,indices,batch=24):
    out=[];det=[]
    net.eval()
    with torch.inference_mode():
        for st in range(0,len(indices),batch):
            i=indices[st:st+batch];e=torch.from_numpy(E[i]).long()
            p,d,a,_=net(torch.from_numpy(X[i]),torch.from_numpy(H[i]),e)
            p=p.softmax(1);p[torch.arange(len(i)),e]=0
            q=p.max(1).values;alt=p.argmax(1)
            prob=q*d.sigmoid()
            out.extend(zip(prob.tolist(),alt.tolist()));det.extend(d.sigmoid().tolist())
    return np.asarray(out),np.asarray(det)
def metric(o,E,Y,S,idx,t):
    e=E[idx];y=Y[idx];a=(o[:,0]>=t)&(o[:,1]!=e);err=e!=y
    ok=a&err&(o[:,1]==y);tp=int(ok.sum());fp=int(a.sum())-tp;fn=int(err.sum())-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,clean_far=float((a&~err).sum()/max(1,(~err).sum())),true_speakers=len(set(S[idx][ok])))
def report(mode,co,vo,E,Y,S,c,d):
    best=None;front=None
    for t in np.unique(np.r_[np.linspace(0,1,201),np.quantile(co[:,0],np.linspace(.5,1,201))]):
        m=metric(co,E,Y,S,c,t);n=m["tp"]+m["fp"]
        if n and m["clean_far"]<=.002 and (front is None or m["tp"]>front[1]["tp"]):front=(float(t),m)
        if n<20 or m["true_speakers"]<3 or m["precision"]<.95 or m["clean_far"]>=.01:continue
        q=m["precision"];lo=(q+1.96**2/(2*n)-1.96*np.sqrt(q*(1-q)/n+1.96**2/(4*n*n)))/(1+1.96**2/n)
        if lo>=.8 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
    print("ADAPT_RESULT",json.dumps(dict(arm=mode,threshold=best[0] if best else None,calibration=best[1] if best else None,development=metric(vo,E,Y,S,d,best[0] if best else np.inf),frontier=metric(vo,E,Y,S,d,front[0]) if front else None,binary_ranking_ap=float(average_precision_score(E[d]!=Y[d],vo[:,0])),exact_candidate_ap=float(average_precision_score((E[d]!=Y[d])&(vo[:,1]==Y[d]),vo[:,0])),release_approved=False)),flush=True)
def train(folder,mode,X,H,E,Y,S,parts,epochs,contrast):
    f,c,d=parts;torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Net(folder,mode)
    trainable=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":[p for p in net.enc.parameters() if p.requires_grad],"lr":2e-5 if mode!="lora" else 2e-4},{"params":list(net.obs.parameters())+list(net.err.parameters())+list(net.attr.parameters())+list(net.proj.parameters()),"lr":8e-4}],weight_decay=.01)
    print("ADAPT_PARAMS",json.dumps(dict(arm=mode,encoder_trainable=sum(p.numel() for p in net.enc.parameters() if p.requires_grad),total_trainable=sum(p.numel() for p in trainable))),flush=True)
    for ep in range(epochs):
        net.train();net.enc.eval();losses=[];updates=0
        for st in np.array_split(rng.permutation(f),int(np.ceil(len(f)/16))):
            x=torch.from_numpy(X[st]);h=torch.from_numpy(H[st]);e=torch.from_numpy(E[st]).long();y=torch.from_numpy(Y[st]).long()
            p,det,a,z=net(x,h,e);err=(e!=y).float()
            ce=F.cross_entropy(p,y)
            bce=F.binary_cross_entropy_with_logits(det,err,reduction="none")
            w=torch.where(err>0,1.5,1.+3*det.detach().sigmoid()**2)
            loss=ce+(bce*w).mean()+.35*F.binary_cross_entropy_with_logits(a,ATTR[y])
            # Pairwise observed-phone contrast: positives share perceived identity;
            # difficult negatives share expected identity but differ in perceived identity.
            sim=z@z.T
            diag=torch.eye(len(y),dtype=torch.bool)
            pos=(y[:,None]==y[None,:])&~diag
            neg=(e[:,None]==e[None,:])&(y[:,None]!=y[None,:])
            if contrast:
                if pos.any():loss=loss+.15*(1-sim[pos]).mean()
                if neg.any():loss=loss+.3*F.relu(sim[neg]-.15).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(trainable,2.);opt.step();losses.append(float(loss.detach()));updates+=1
        print("ADAPT_EPOCH",json.dumps(dict(arm=mode,epoch=ep+1,updates=updates,loss=float(np.mean(losses)))),flush=True)
    co,_=scores(net,X,H,E,c);vo,_=scores(net,X,H,E,d)
    report(mode+("_contrast" if contrast else "_multitask"),co,vo,E,Y,S,c,d)
    del net,opt
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--modes",nargs="+",choices=["frozen","last2","last4","lora"],default=["frozen","last2"]);p.add_argument("--epochs",type=int,default=2);p.add_argument("--contrast",action="store_true");a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    X,H,E,Y,S,parts=collect(a.work)
    folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision=PIN,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    for mode in a.modes:train(folder,mode,X,H,E,Y,S,parts,a.epochs,a.contrast)
if __name__=="__main__":main()
