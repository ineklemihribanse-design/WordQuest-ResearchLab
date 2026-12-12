"""Official SLR101 source intake and five-rater agreement audit.
No third-party mirror metadata exception, no audio or per-speaker exports.
First download records observed SHA-256; do not treat that as preverified pin.
Original official split is previously used development, not a new holdout."""
import argparse,collections,hashlib,json,re,tarfile,urllib.request,math
from pathlib import Path,PurePosixPath
URL="https://www.openslr.org/resources/101/speechocean762.tar.gz"
MAX=650_000_000
PHONES=set("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split())
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def download(work):
    path=work/"speechocean762.tar.gz";h=hashlib.sha256();n=0
    with urllib.request.urlopen(URL,timeout=90) as r,path.open("wb") as f:
        while True:
            b=r.read(1024*1024)
            if not b:break
            n+=len(b)
            if n>MAX:raise ValueError("archive exceeds bound")
            h.update(b);f.write(b)
    if not 400_000_000<=n<=MAX:raise ValueError("unexpected archive size")
    emit("SLR101_SOURCE",url=URL,license_source="https://www.openslr.org/101/",license="CC BY 4.0 upstream",bytes=n,observed_sha256=h.hexdigest(),preverified_sha256=False)
    return path
def index(t):
    out={}
    for m in t.getmembers():
        p=PurePosixPath(m.name)
        if p.is_absolute() or ".." in p.parts or m.issym() or m.islnk():raise ValueError("unsafe archive member")
        if m.isfile():
            if str(p) in out:raise ValueError("duplicate file")
            out[str(p)]=m
    return out
def one(idx,suffix):
    matches=[k for k in idx if k==suffix or k.endswith("/"+suffix)]
    if len(matches)!=1:raise ValueError("expected exactly one "+suffix)
    return matches[0]
def read(t,idx,key,limit=64_000_000):
    m=idx[key]
    if not 0<m.size<=limit:raise ValueError("member size")
    with t.extractfile(m) as f:b=f.read(limit+1)
    if len(b)!=m.size:raise ValueError("member length")
    return b
def norm(p):return re.sub("[012]$","",p.upper())
def tokens(s):
    return s.split() if isinstance(s,str) else list(s)
def parse_vote(text,ref):
    # Exact sequence check. [] insertion is separate, () is error or missing,
    # {} is correct accented. Unrecognized notation abstains, never invents identity.
    seq=[];ins=0
    for tok in tokens(text):
        if tok.startswith("[") and tok.endswith("]"):
            if norm(tok[1:-1]) not in PHONES:return None
            ins+=1;continue
        if tok.startswith("(") and tok.endswith(")"):p=tok[1:-1];v=0
        elif tok.startswith("{") and tok.endswith("}"):p=tok[1:-1];v=1
        else:p=tok;v=2
        p=norm(p)
        if p not in PHONES:return None
        seq.append((p,v))
    if [p for p,_ in seq]!=ref:return None
    return [v for _,v in seq],ins
def selftest():
    assert parse_vote("B (EH0) {R} [L]",["B","EH","R"])==([2,0,1],1)
    assert parse_vote("B R",["B","EH","R"]) is None
    assert parse_vote("B (X) R",["B","EH","R"]) is None

# Training uses the digest observed in successful official intake 48939559346.
import io,sys,time,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import soundfile as sf
from scipy.signal import resample_poly
from expert_vote_acceptance_audit_v1 import evaluate
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
MODEL="Peacockery/hubert-base-phoneme-en"
REV="132c3327b3150dc081f14035e1d31adb6db5074a"
ARCHIVE_SHA="876c34b828c2ebcc35ba2ff1ba5947d50e6b0162fc4a4af91db0942422b3bdd5"
PHONE=sorted(PHONES);PID={p:i for i,p in enumerate(PHONE)}
def data(work):
    path=download(work)
    with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==ARCHIVE_SHA
    with tarfile.open(path,"r:gz") as t:
        ix=index(t)
        detail=json.loads(read(t,ix,one(ix,"scores-detail.json")).decode("utf-8-sig"))
        scores=json.loads(read(t,ix,one(ix,"scores.json")).decode("utf-8-sig"))
        splits={k:dict(line.split() for line in read(t,ix,one(ix,k+"/utt2spk")).decode("utf-8-sig").splitlines() if line.strip()) for k in ("train","test")}
    assert all(len(v)==2500 for v in splits.values()) and not set(splits["train"].values())&set(splits["test"].values())
    assert not set(splits["train"])&set(splits["test"])
    cal=set(sorted(set(splits["train"].values()),key=lambda s:hashlib.sha256(("so762-cal:"+s).encode()).hexdigest())[:31])
    records={}
    for k,d in splits.items():
        for u,sp in d.items():
            part="dev" if k=="test" else "cal" if sp in cal else "fit"
            ref=[];labels=[];avg=[]
            assert u in detail and u in scores
            dw=detail[u]["words"];sw=scores[u]["words"]
            if len(dw)!=len(sw):continue
            for a,b in zip(dw,sw):
                p=[norm(v) for v in tokens(a["ref-phones"])]
                bp=[norm(v) for v in tokens(b.get("phones",[]))];q=b.get("phones-accuracy",[])
                if not p or p!=bp or any(v not in PID for v in p) or len(p)!=len(q):
                    ref=[];break
                votes=[parse_vote(v,p) for v in a["phones"]] if isinstance(a["phones"],list) and len(a["phones"])==5 else []
                # Keep canonical sequence even if votes invalid; mark supervision missing.
                for i,ph in enumerate(p):
                    ref.append(PID[ph]);avg.append(float(q[i]))
                    labels.append(np.bincount([v[0][i] for v in votes],minlength=3).astype("f")/5 if len(votes)==5 and all(v is not None for v in votes) else np.full(3,np.nan,dtype="f"))
            if ref:records[u]=(part,sp,np.array(ref),np.stack(labels),np.array(avg))
    assert len(records)==5000, "unresolved official utterance coverage"
    assert sum(int(np.isfinite(r[3]).all(1).sum()) for r in records.values())==94445, "official vote slot coverage mismatch"
    emit("EXPERT_INTAKE",records=len(records),official_records=5000,split_counts=dict(collections.Counter(r[0] for r in records.values())),speaker_counts={k:len({r[1] for r in records.values() if r[0]==k}) for k in ("fit","cal","dev")},archive_sha256=ARCHIVE_SHA)
    # Stream archive once, do not extract arbitrary filenames.
    seen=set();audio_hash={};out=[];audit=collections.Counter()
    with tarfile.open(path,"r|gz") as t:
        for member in t:
            if not member.isfile() or not member.name.lower().endswith(".wav"):continue
            u=PurePosixPath(member.name).stem
            if u not in records:continue
            assert u not in seen;seen.add(u);r=records[u]
            if not 0<member.size<=4_000_000:audit["size"]+=1;out.append((r,None));continue
            with t.extractfile(member) as f:b=f.read()
            h=hashlib.sha256(b).hexdigest()
            if h in audio_hash:
                assert audio_hash[h]==r[0],"duplicate across splits"
                audit["duplicate"]+=1;out.append((r,None));continue
            audio_hash[h]=r[0]
            try:x,sr=sf.read(io.BytesIO(b),dtype="float32")
            except Exception:audit["decode"]+=1;out.append((r,None));continue
            if x.ndim!=1 or sr<=0 or not np.isfinite(x).all():audit["invalid"]+=1;out.append((r,None));continue
            if sr!=16000:
                k=math.gcd(sr,16000);x=resample_poly(x,16000//k,sr//k).astype("f")
            if not 0.2<=len(x)/16000<=20 or x.std()<1e-5:audit["length_or_silence"]+=1;out.append((r,None));continue
            out.append((r,x))
    assert seen==set(records)
    emit("EXPERT_AUDIO",eligible=sum(x is not None for _,x in out),missing=sum(x is None for _,x in out),audit=dict(audit),scope="all labeled slots retained even if audio invalid")
    return out
def posterior(lp,seq,blank):
    if not len(seq):return None
    states=np.full(2*len(seq)+1,blank,dtype=int);states[1::2]=seq
    skip=np.r_[False,False,(states[2:]!=blank)&(states[2:]!=states[:-2])]
    em=lp[:,states];fw=np.full_like(em,-np.inf);prev=np.full(len(states),-np.inf);prev[0]=0
    for i,row in enumerate(em):
        prev=row+np.logaddexp(np.logaddexp(prev,np.r_[-np.inf,prev[:-1]]),np.where(skip,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf));fw[i]=prev
    z=np.logaddexp(prev[-1],prev[-2])
    if not np.isfinite(z):return None
    bw=np.full_like(em,-np.inf);bw[-1,-2:]=0
    for i in range(len(em)-2,-1,-1):
        nxt=bw[i+1]+em[i+1];bw[i]=np.logaddexp(np.logaddexp(nxt,np.r_[nxt[1:],-np.inf]),np.r_[np.where(skip[2:],nxt[2:],-np.inf),-np.inf,-np.inf])
    w=np.exp(np.minimum(0,fw+bw-z))[:,1::2].T
    return w.astype("f")
def extract(records,device):
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    enc=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).to(device).eval()
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True);v=json.load(open(folder+"/vocab.json"))
    ids={norm(k):j for k,j in v.items() if norm(k) in PID};assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]);blank=enc.config.pad_token_id
    rng=np.random.default_rng(762);proj=torch.from_numpy((rng.normal(size=(enc.config.hidden_size,96))/np.sqrt(enc.config.hidden_size)).astype("f")).to(device)
    rows={k:[] for k in ("fit","cal","dev")};audit=collections.Counter();n=0
    for (part,sp,ref,y,avg),x in records:
        good=np.isfinite(y).all(1)
        if x is None:
            for j in np.flatnonzero(good):rows[part].append((sp,int(ref[j]),y[j],float(avg[j]),None))
            audit[part+"_audio_unavailable"]+=1;n+=1;continue
        inp=ex(x,sampling_rate=16000,return_tensors="pt").input_values.to(device)
        with torch.inference_mode():
            o=enc(inp,output_hidden_states=True)
            lp=o.logits[0].float().log_softmax(-1).cpu().numpy();w=posterior(lp,tid[ref],blank)
            if w is not None:
                duration=w.sum(1);wn=w/np.maximum(duration[:,None],1e-8)
                ww=torch.from_numpy(wn).to(device)
                hs=torch.cat([ww@(o.hidden_states[j][0].float()@proj) for j in (4,8,12)],1).cpu().numpy()
                probs=wn@np.exp(lp)
                f=np.c_[hs,probs[:,tid],probs[:,blank],np.log(np.maximum(duration,.001)),np.eye(39,dtype="f")[ref]].astype("f")
                covered=(duration>=.1)&np.isfinite(f).all(1)
            else:covered=np.zeros(len(ref),bool);f=np.zeros((len(ref),368),dtype="f");audit[part+"_alignment_fail"]+=1
        for j in np.flatnonzero(good):
            rows[part].append((sp,int(ref[j]),y[j],float(avg[j]),f[j] if covered[j] else None))
        n+=1
        if n%250==0:emit("EXPERT_FEATURE_PROGRESS",utterances=n,total=len(records),device=str(device),slots={k:len(v) for k,v in rows.items()})
    assert sum(map(len,rows.values()))==94445, "lost labeled slots"
    emit("EXPERT_FEATURES",counts={k:len(v) for k,v in rows.items()},covered={k:sum(r[4] is not None for r in v) for k,v in rows.items()},audit=dict(audit),model_revision=REV)
    return rows
class Head(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Linear(d,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,3))
    def forward(self,x):return self.net(x)
def measure(y,score,t):
    bad=np.rint(y[:,0]*5).astype(int);err=bad>=3;clean=bad==0;accent=clean&(y[:,1]>0);disputed=(bad>0)&(bad<3)
    a=np.isfinite(score)&(score>=t);tp=int((a&err).sum());n=int(a.sum());fp=int((a&clean).sum())
    return dict(events=int(err.sum()),clean=int(clean.sum()),alerts=n,tp=tp,precision=tp/n if n else None,recall=tp/max(1,int(err.sum())),clean_far=fp/max(1,int(clean.sum())),accent_far=int((a&accent).sum())/max(1,int(accent.sum())),disputed_alerts=int((a&disputed).sum()))
def choose(y,q):
    ix=np.flatnonzero(np.isfinite(q));ix=ix[np.argsort(-q[ix],kind="stable")]
    if not len(ix):return None,None
    end=np.r_[np.flatnonzero(np.diff(q[ix])!=0),len(ix)-1];bad=np.rint(y[:,0]*5).astype(int);err=bad>=3;clean=bad==0;accent=clean&(y[:,1]>0)
    tp=np.cumsum(err[ix])[end];fp=np.cumsum(clean[ix])[end];fa=np.cumsum(accent[ix])[end];n=end+1
    ok=(fp/max(1,clean.sum())<=.002)&(fa/max(1,accent.sum())<=.002)
    strict=np.flatnonzero(ok&(tp/n>=.95)&(tp/max(1,err.sum())>=.70)&(n>=20))
    front=np.flatnonzero(ok&(tp>0))
    def pick(v):
        if not len(v):return None
        j=max(v,key=lambda i:(tp[i],tp[i]/n[i]));return float(q[ix[end[j]]])
    return pick(strict),pick(front)
def train(rows,device,epochs):
    from diagnosis_tail_rank_v1 import mine, objective
    def error_logit(z):return z[:,0]-torch.logsumexp(z[:,1:],dim=1)
    parts={}
    for k,rs in rows.items():
        valid=np.array([r[4] is not None for r in rs]);ix=np.flatnonzero(valid)
        y=np.stack([r[2] for r in rs]);avg=np.array([r[3] for r in rs]);x=np.stack([rs[i][4] for i in ix])
        parts[k]=(ix,x,y,avg)
    fi,fx,fy,fa=parts["fit"];mu=fx.mean(0);sd=np.maximum(fx.std(0),1e-5)
    def tensor(x):return torch.from_numpy(np.clip((x-mu)/sd,-12,12).astype("f")).to(device)
    xx=tensor(fx);votes=torch.from_numpy(fy[fi]).to(device);avg=torch.from_numpy(fa[fi].astype("f")).to(device)
    reports=[]
    for arm in ("average_hard","five_vote_soft","five_vote_tail","global_hard_negative_rank"):
        torch.manual_seed(762);model=Head(xx.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
        target=votes if arm!="average_hard" else F.one_hot(torch.where(avg<.5,0,torch.where(avg<2,1,2)).long(),3).float()
        for ep in range(epochs):
            if arm=='global_hard_negative_rank':
                model.eval()
                with torch.inference_mode():
                    fit_logits=torch.cat([error_logit(model(z)) for z in xx.split(512)])
                hard_ids=mine(fit_logits,votes)
            model.train();total=0.
            for batch in torch.randperm(len(xx),device=device).split(512):
                logits=model(xx[batch]);y=target[batch];loss=-(y*logits.log_softmax(-1)).sum(-1)
                weights=1+3*y[:,0]+.8*y[:,1];L=(loss*weights).mean()
                if arm=="five_vote_tail":
                    p=logits.softmax(-1)[:,0];clean=y[:,0]==0;err=y[:,0]>=.6
                    if clean.any():L=L+.5*p[clean].topk(max(1,int(clean.sum().item()*.05))).values.mean()
                    if err.any() and clean.any():L=L+.3*F.softplus(p[clean].topk(max(1,int(clean.sum().item()*.05))).values[None,:]-p[err][:,None]+.2).mean()
                if arm=="global_hard_negative_rank":
                    hard_batch=hard_ids[torch.randperm(len(hard_ids),device=device)[:64]]
                    hard=error_logit(model(xx[hard_batch])) if len(hard_batch) else None
                    L=objective(error_logit(logits),votes[batch],hard)
                opt.zero_grad(set_to_none=True);L.backward();opt.step();total+=float(L.detach())*len(batch)
            if ep in (0,epochs-1) or (ep+1)%5==0:emit("EXPERT_EPOCH",arm=arm,epoch=ep+1,epochs=epochs,loss=total/len(xx),device=str(device))
        model.eval();pred={}
        for k in ("cal","dev"):
            ii,x,y,_=parts[k];q=np.full(len(y),-np.inf)
            with torch.inference_mode():q[ii]=torch.cat([model(z).softmax(-1)[:,0].cpu() for z in tensor(x).split(512)]).numpy()
            pred[k]=q
        cy=parts["cal"][2];dy=parts["dev"][2];strict,front=choose(cy,pred["cal"])
        report=dict(arm=arm,strict_threshold=strict,frontier_threshold=front,cal_strict=measure(cy,pred["cal"],strict) if strict is not None else None,dev_strict=measure(dy,pred["dev"],strict) if strict is not None else None,cal_frontier=measure(cy,pred["cal"],front) if front is not None else None,dev_frontier=measure(dy,pred["dev"],front) if front is not None else None,release_approved=False,status="completed")
        for k,y in (("cal",cy),("dev",dy)):
            rs=rows[k];speakers=np.array([r[0] for r in rs]);expected=np.array([r[1] for r in rs],dtype=int)
            for policy,t in (("strict",strict),("frontier",front)):
                result=evaluate(y,pred[k],speakers,expected,t,bootstrap=500)
                report[k+"_"+policy+"_audit"]=result
        reports.append(report);emit("EXPERT_TRAIN_RESULT",**{k:v for k,v in report.items() if not k.endswith("_audit")});emit("EXPERT_AUDIT",arm=arm,dev_frontier=report["dev_frontier_audit"]["total"],dev_strict=report["dev_strict_audit"]["total"],intervals=report["dev_frontier_audit"]["cluster_intervals"],release_eligible=False)
    return reports
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--epochs",type=int,default=30);p.add_argument("--require-gpu",action="store_true");a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True);selftest()
    torch.manual_seed(762);torch.set_num_threads(2)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.require_gpu:assert dev.type=="cuda","GPU requested but unavailable"
    emit("EXPERT_DEVICE",device=str(dev),gpu_count=torch.cuda.device_count(),epochs=a.epochs,scope="frozen encoder, three independently trained neural heads; no full backbone adaptation")
    rs=data(a.work);rows=extract(rs,dev);del rs;reports=train(rows,dev,a.epochs)
    out=dict(status="completed",reports=reports,device=str(dev),release_approved=False,scope="official reused development cohort; all 94445 vote slots retained, team2 acceptance audit; human majority error detection only, no exact edit diagnosis or new holdout")
    (a.out/"expert_training_summary.json").write_text(json.dumps(out,allow_nan=False));emit("EXPERT_TRAIN_TERMINAL",**out)
if __name__=="__main__":main()
