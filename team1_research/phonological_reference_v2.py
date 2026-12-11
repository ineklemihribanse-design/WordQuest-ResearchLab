"""Phonological multitask and fit-only reference bank on full eligible
L2-ARCTIC research annotations. No model export, no commercial use."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from learner_boundary_experts import parse,SPLIT,PHONES,acoustic
from full_natural_intake_v1 import acquire
from ctc_event_hard_negatives import get_model,canonical
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
# Broad articulatory classes, not an IPA mapping or normative accent judgment.
GROUPS=("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW",
"AA AE AH AO AW AY B D DH EH ER EY G IH IY JH L M N NG OW OY R UH UW V W Y Z ZH",
"P B T D K G","F V TH DH S Z SH ZH HH","CH JH","M N NG","L R W Y",
"P B M","F V","TH DH","T D S Z N L R","SH ZH CH JH","K G NG","W","Y","HH",
"IH IY UH UW","EH ER EY AH OW","AA AE AO AW AY","IY IH EH AE EY","UW UH OW AO AA","AW AY EY OW OY")
AUX=np.array([[p in group.split() for group in GROUPS] for p in PHONES],dtype="f")
def pool(x,t,lo,hi):
    ix=np.flatnonzero((t>=max(0,lo))&(t<hi))
    if not len(ix):ix=np.array([int(np.argmin(abs(t-(lo+hi)/2)))])
    return x[ix].mean(0)
def collect(work,cap):
    ex,m,tid,blank,st,rf=get_model();rows=[];seen={};audit=collections.Counter()
    rng=np.random.default_rng(762);proj=rng.normal(size=(m.config.hidden_size,64)).astype("f")/np.sqrt(m.config.hidden_size)
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"));match=canonical(gold,auto)
        if match is None or not auto:audit["unmatched"]+=1;continue
        ref,_=match;h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("duplicate across speakers")
            continue
        seen[h]=sp;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
        x=x.astype("f")/32768
        if sr!=16000:
            d=math.gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        with torch.inference_mode():
            out=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
            p=out.logits[0].softmax(-1).numpy()[:,tid]
            h=np.concatenate([out.hidden_states[j][0].numpy()@proj for j in (4,8,12)],1)
        t=(np.arange(len(p))*st+(rf-1)/2)/16000
        for i,r in enumerate(ref):
            if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
            lo,hi=auto[i][4:6];e=r[1];y=r[2];event=r[3]=="substitution";clean=r[3]=="none"
            z=None;post=None
            if 0<=lo<hi<=len(x)/16000+.02 and hi-lo<=1.5:
                mid=(lo+hi)/2
                z=np.r_[pool(h,t,lo,mid),pool(h,t,mid,hi),acoustic(x,lo,hi)].astype("f")
                post=pool(p,t,lo-.02,hi+.02).astype("f")
                if not np.isfinite(z).all():z=post=None
            rows.append((sp,e,y,event,clean,z,post))
        audit["used"]+=1
        if (n+1)%100==0:emit("PHONO_PROGRESS",clips=n+1,used=audit["used"],slots=len(rows))
    emit("PHONO_BANK",audit=dict(audit),slots=len(rows))
    return rows
class PhoneNet(nn.Module):
    def __init__(self,d):
        super().__init__();self.enc=nn.Sequential(nn.Linear(d,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.12),nn.Linear(192,128),nn.GELU())
        self.phone=nn.Linear(128,39);self.aux=nn.Linear(128,AUX.shape[1])
    def forward(self,x):
        h=self.enc(x);return self.phone(h),self.aux(h)
def train(rows):
    S=np.array([r[0] for r in rows]);E=np.array([r[1] for r in rows]);Y=np.array([r[2] for r in rows]);T=np.array([r[3] for r in rows],bool);C=np.array([r[4] for r in rows],bool);V=np.array([r[5] is not None for r in rows]);part=np.array([SPLIT[s] for s in S])
    f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert not set(S[f])&set(S[d]) and not set(S[f])&set(S[c])
    ix=np.flatnonzero(V);ff=np.flatnonzero(part[ix]=="fit");cc=np.flatnonzero(part[ix]=="cal");dd=np.flatnonzero(part[ix]=="dev")
    X=np.stack([rows[i][5] for i in ix]);post=np.stack([rows[i][6] for i in ix]);e=E[ix];y=Y[ix];clean=C[ix];event=T[ix]
    sc=StandardScaler().fit(X[ff]);X=sc.transform(X).clip(-12,12).astype("f")
    xx=torch.from_numpy(X);yy=torch.from_numpy(y.astype("int64"));aa=torch.from_numpy(AUX)
    fit=ff[y[ff]>=0];valid=cc[y[cc]>=0];assert len(fit)>100 and len(valid)>100
    scores={}
    for name,weight in (("phone_only",0.),("phonological_multitask",.6)):
        torch.manual_seed(762);rng=np.random.default_rng(762);net=PhoneNet(X.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
        best=-1.;state=None;counts=np.bincount(y[fit],minlength=39)
        w=torch.from_numpy(np.sqrt(np.maximum(counts.max(),1)/np.maximum(counts,1)).clip(1,5).astype("f"))
        for ep in range(12):
            net.train()
            for j in np.array_split(rng.permutation(fit),max(1,math.ceil(len(fit)/384))):
                p,a=net(xx[j]);label=yy[j];loss=F.cross_entropy(p,label,weight=w)+weight*F.binary_cross_entropy_with_logits(a,aa[label])
                opt.zero_grad();loss.backward();opt.step()
            net.eval()
            with torch.no_grad():
                pred=net(xx[valid])[0].argmax(1).numpy()
            acc=float(np.mean([np.mean(pred[y[valid]==k]==k) for k in np.unique(y[valid])]))
            if acc>best:best=acc;state={k:v.detach().clone() for k,v in net.state_dict().items()}
            emit("PHONO_EPOCH",arm=name,epoch=ep+1,cal_macro=acc)
        net.load_state_dict(state);net.eval()
        with torch.no_grad():probs=np.concatenate([net(xx[j])[0].softmax(1).numpy() for j in np.array_split(np.arange(len(ix)),max(1,math.ceil(len(ix)/1024)))])
        scores[name]=probs
    # Clean examples only, fit speakers only, several prototypes per phone.
    unit=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-8);sim=np.full((len(ix),39),-2.,dtype="f")
    for k in range(39):
        ids=ff[(e[ff]==k)&clean[ff]]
        if len(ids)<8:continue
        km=MiniBatchKMeans(n_clusters=min(8,len(ids)//4),random_state=762,n_init=3,batch_size=256).fit(unit[ids])
        v=km.cluster_centers_;v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8);sim[:,k]=(unit@v.T).max(1)
    scores["referencebank"]=sim
    scores["ctc"]=post
    # Independent direct error detector from fit acoustic evidence, with
    # canonical phone context only; no prototype features in fitting.
    feat=np.c_[X,np.eye(39)[e],post]
    det=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=24,l2_regularization=5,random_state=762).fit(feat[ff],event[ff],sample_weight=np.where(event[ff],4.,1.))
    dp=det.predict_proba(feat)[:,1]
    # No trained stack on held data. Compare fixed fusion rules, calibrate
    # only thresholds. Unknown/other errors kept as non-clean false alarms.
    for name,p in scores.items():
        z=p.copy();z[np.arange(len(ix)),e]=-np.inf;alt=z.argmax(1);margin=z.max(1)-p[np.arange(len(ix)),e]
        conf=z.max(1)
        if name=="referencebank":conf=np.clip((conf+1)/2,0,1)
        for rule,raw in (("identity_margin",margin),("event_identity_fusion",dp*np.maximum(conf,0.))):
            q=np.full(len(rows),-np.inf);a=np.full(len(rows),-1);q[ix]=raw;a[ix]=alt;exact=T&(a==Y)&V
            for far in (.002,.01,.05):
                gate,front=choose(q[c],exact[c],T[c],C[c],S[c],goal=.95,far=far)
                emit("PHONO_RESULT",arm=name,rule=rule,far=far,identity_ceiling=float(exact[d].sum()/max(1,T[d].sum())),gate_cal=gate[1] if gate else None,gate_dev=stats(q[d],exact[d],T[d],C[d],S[d],gate[0] if gate else np.inf),frontier_cal=front[1] if front else None,frontier_dev=stats(q[d],exact[d],T[d],C[d],S[d],front[0]) if front else None,release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cap",type=int,default=0);ap.add_argument("--work",type=Path,required=True);a=ap.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);assert AUX.shape==(39,len(GROUPS))
    train(collect(a.work,a.cap));emit("PHONO_TERMINAL",scope="full eligible natural mirror; coarse articulatory targets and clean-reference prototypes; reused held speakers; no independent test or commercial weights",release_approved=False)
