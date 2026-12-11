"""Frozen HuBERT intermediate representations vs matched posterior-only
detector, natural reference phone/gap labels. L2-ARCTIC research only.
No weights, row-level data, audio or product acceptance exported."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from learner_boundary_experts import acquire,parse,SPLIT
from ctc_event_hard_negatives import get_model,canonical
from decisionlab_score_audit import choose,stats
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def pool(h,t,lo,hi):
    idx=np.flatnonzero((t>=max(0,lo))&(t<hi))
    if not len(idx):idx=np.array([int(np.argmin(abs(t-(lo+hi)/2)))])
    return h[idx].mean(0)
def feature(h,prob,t,auto,i,kind,tid):
    n=len(auto)
    if kind=="ins":
        if not 0<i<n:return None
        le,re=auto[i-1][1],auto[i][1]
        pivot=(auto[i-1][5]+auto[i][4])/2
        lo,hi=pivot-.06,pivot+.06
        expected=-1
    else:
        lo,hi=auto[i][4:6];expected=auto[i][1]
        le=auto[i-1][1] if i else -1
        re=auto[i+1][1] if i+1<n else -1
    if not 0<hi or not lo<hi or hi-lo>1.5 or min(expected,le,re)<-1 or max(expected,le,re)>=39:return None
    mid=(lo+hi)/2
    windows=[(lo-.08,lo),(lo,mid),(mid,hi),(hi,hi+.08),(lo-.04,hi+.04)]
    # Temporal summaries, no gold boundaries or human event label used here.
    post=np.concatenate([pool(prob,t,l,r) for l,r in windows])
    context=np.r_[np.eye(40)[expected+1],np.eye(40)[le+1],np.eye(40)[re+1],np.log(max(hi-lo,.005))]
    hidden=np.concatenate([pool(q,t,l,r) for q in h for l,r in windows[:4]])
    return np.r_[post,context].astype("f"),hidden.astype("f"),expected
def collect(work,cap,kind):
    ex,m,tid,blank,st,rf=get_model();rows=[];seen={};audit=collections.Counter()
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"));match=canonical(gold,auto)
        if match is None or not auto:audit["unmatched"]+=1;continue
        ref,gaps=match;digest=hashlib.sha256(w.read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[digest]=sp;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
        x=x.astype("f")/32768
        if sr!=16000:
            d=math.gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        with torch.inference_mode():
            out=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
            prob=out.logits[0].softmax(-1).numpy()
            h=[out.hidden_states[j][0].numpy() for j in (4,8,12)]
        t=(np.arange(len(prob))*st+(rf-1)/2)/16000
        for i in (range(1,len(ref)) if kind=="ins" else range(len(ref))):
            if kind=="ins":
                gs=gaps[i]
                if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                event=bool(gs);actual=gs[0] if gs else -1;clean=not gs
            else:
                r=ref[i]
                if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
                event=r[3]==("substitution" if kind=="sub" else "deletion")
                actual=r[2] if event and kind=="sub" else -1;clean=r[3]=="none"
            z=feature(h,prob,t,auto,i,kind,tid)
            # All eligible labels retained, including uncovered ones.
            rows.append((sp,event,actual,clean,z))
        audit["used"]+=1
        if (n+1)%48==0:emit("REP_PROGRESS",kind=kind,clips=n+1,rows=len(rows))
    emit("REP_BANK",kind=kind,rows=len(rows),audit=dict(audit))
    return rows
class Net(nn.Module):
    def __init__(self,n,classes):
        super().__init__();self.enc=nn.Sequential(nn.Linear(n,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,128),nn.GELU())
        self.event=nn.Linear(128,1);self.identity=nn.Linear(128,classes)
    def forward(self,x):
        h=self.enc(x);return self.event(h).flatten(),self.identity(h)
def train(rows,kind):
    S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool);Y=np.array([r[2] for r in rows]);C=np.array([r[3] for r in rows],bool)
    V=np.array([r[4] is not None for r in rows]);part=np.array([SPLIT[s] for s in S])
    ids=np.flatnonzero(V);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert not set(S[f])&set(S[c]) and not set(S[f])&set(S[d]) and not set(S[c])&set(S[d])
    ff=np.flatnonzero(part[ids]=="fit");cc=np.flatnonzero(part[ids]=="cal");dd=np.flatnonzero(part[ids]=="dev")
    target=T[ids];actual=Y[ids];expected=np.array([rows[i][4][2] for i in ids])
    post=np.stack([rows[i][4][0] for i in ids]);hidden=np.stack([rows[i][4][1] for i in ids])
    # float32 matrices bounded by cohort cap, fit-only normalization.
    p=StandardScaler().fit(post[ff]);post=p.transform(post).clip(-12,12).astype("f")
    # Feature selection using fit-only variance, bounded latent dimensionality.
    # No cal/dev labels or features used in fitting scaler or selection.
    from sklearn.decomposition import PCA
    h=StandardScaler().fit(hidden[ff]);hfit=h.transform(hidden[ff]).astype("f")
    pca=PCA(n_components=min(192,len(ff)-1,hidden.shape[1]),svd_solver="randomized",random_state=762)
    pca.fit(hfit);del hfit
    hh=[]
    for a in range(0,len(hidden),1024):hh.append(pca.transform(h.transform(hidden[a:a+1024])).astype("f"))
    del hidden
    hh=np.concatenate(hh);h2=StandardScaler().fit(hh[ff]);hh=h2.transform(hh).clip(-12,12).astype("f")
    emit("REP_SUPPORT",kind=kind,events=[int(T[i].sum()) for i in (f,c,d)],coverage=[float(V[i].mean()) for i in (f,c,d)],latent_dimensions=hh.shape[1])
    for name,X in (("posterior_only",post),("hidden_plus_reference",np.c_[hh,post[:,-121:]]),("posterior_hidden_fusion",np.c_[post,hh])):
        torch.manual_seed(762);rng=np.random.default_rng(762)
        net=Net(X.shape[1],39);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
        xx=torch.from_numpy(X.astype("f"));tt=torch.from_numpy(target.astype("f"));yy=torch.from_numpy(actual.astype("int64"))
        best=None;state=None
        for ep in range(12):
            net.train();losses=[]
            for ix in np.array_split(rng.permutation(ff),max(1,math.ceil(len(ff)/256))):
                q,z=net(xx[ix]);t=tt[ix]
                loss=(F.binary_cross_entropy_with_logits(q,t,reduction="none")*torch.where(t>0,4.,1.)).mean()
                if kind!="del":
                    keep=(t>0)&(yy[ix]>=0)
                    if keep.any():loss=loss+F.cross_entropy(z[keep],yy[ix][keep])
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step();losses.append(float(loss.detach()))
            def predict(ix):
                net.eval();qq=[];zz=[]
                with torch.no_grad():
                    for j in np.array_split(ix,max(1,math.ceil(len(ix)/512))):
                        a,b=net(xx[j]);qq.append(a.sigmoid().numpy());zz.append(b.numpy())
                q=np.concatenate(qq);z=np.concatenate(zz)
                if kind=="sub":z[np.arange(len(ix)),np.maximum(expected[ix],0)]=-1e6
                probs=torch.from_numpy(z).softmax(1).numpy();alt=probs.argmax(1) if kind!="del" else np.full(len(ix),-1)
                conf=probs.max(1) if kind!="del" else np.ones(len(ix))
                return q,alt,conf
            q,alt,conf=predict(cc);exact=target[cc]&(alt==actual[cc])
            score=q*conf
            key=float(average_precision_score(exact,score)) if exact.any() else 0.
            if best is None or key>best:best=key;state={k:v.detach().clone() for k,v in net.state_dict().items()}
            emit("REP_EPOCH",kind=kind,arm=name,epoch=ep+1,loss=float(np.mean(losses)),cal_exact_ap=key)
        net.load_state_dict(state)
        q=np.full(len(rows),-np.inf);alt=np.full(len(rows),-2);conf=np.zeros(len(rows))
        for ix in (cc,dd):
            qq,aa,co=predict(ix);q[ids[ix]]=qq;alt[ids[ix]]=aa;conf[ids[ix]]=co
        exact=T&(alt==Y)&V
        for rule,score in (("event",q),("joint",np.where(V,q*conf,-np.inf))):
            for far in (.002,.01):
                gate,front=choose(score[c],exact[c],T[c],C[c],S[c],goal=.95,far=far)
                emit("REP_RESULT",kind=kind,arm=name,rule=rule,far=far,gate_cal=gate[1] if gate else None,gate_dev=stats(score[d],exact[d],T[d],C[d],S[d],gate[0] if gate else np.inf),frontier_cal=front[1] if front else None,frontier_dev=stats(score[d],exact[d],T[d],C[d],S[d],front[0]) if front else None,identity_ceiling=float(exact[d].sum()/max(1,T[d].sum())),release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--kind",choices=("sub","del","ins"),required=True);ap.add_argument("--cap",type=int,default=60);ap.add_argument("--work",type=Path,required=True);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    t=np.arange(50)*.02;h=[np.ones((50,16),dtype="f") for _ in range(3)];p=np.ones((50,40),dtype="f")/40
    z=feature(h,p,t,[("X",j,j,"none",.1+j*.12,.22+j*.12) for j in range(3)],1,a.kind,np.arange(1,40));assert z is not None and np.isfinite(z[0]).all() and np.isfinite(z[1]).all()
    rows=collect(a.work,a.cap,a.kind);train(rows,a.kind)
    emit("REP_TERMINAL",kind=a.kind,scope="frozen contextual hidden layers 4/8/12, fit-only PCA, matched neural heads, reused L2 dev, no independent test, no model export",release_approved=False)
