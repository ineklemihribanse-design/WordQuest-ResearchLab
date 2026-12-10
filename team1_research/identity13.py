"""Twelve-fit-speaker independent acoustic identity and conditional verification.
Same L2-ARCTIC reused development cohort, no final test, matched substitutions only.
No utterance identifiers, restricted feature arrays or trained weights exported.
"""
import argparse,json,tempfile,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from full_l2_target_experts import collect
from learner_boundary_experts import PHONES,SPLIT
from physical_multiscale import ATTR
from verifier_thresholds import select_threshold
def emit(tag,**kw):print(tag,json.dumps(kw,allow_nan=False),flush=True)
class Identity(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(n,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.15),nn.Linear(160,80),nn.GELU())
        self.phone=nn.Linear(80,39)
        self.attr=nn.Linear(80,ATTR.shape[1])
        self.det=nn.Sequential(nn.Linear(80+39,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x,e):
        h=self.enc(x)
        # Expected phoneme never enters identity or attribute heads.
        return self.phone(h),self.attr(h),self.det(torch.cat((h,F.one_hot(e,39).float()),1)).squeeze(1)
def train_predict(A,G,E,Y,S,tr,te,mode):
    assert not set(S[tr])&set(S[te])
    if mode=="auto":x=A[tr];ix=tr
    elif mode=="gold":x=G[tr];ix=tr
    else:x=np.concatenate((A[tr],G[tr]));ix=np.tile(tr,2)
    imp=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
    scale=make_pipeline(imp,StandardScaler())
    z=scale.fit_transform(x).clip(-12,12).astype("f")
    v=scale.transform(A[te]).clip(-12,12).astype("f")
    assert np.isfinite(z).all() and np.isfinite(v).all()
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Identity(z.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    X=torch.from_numpy(z);e=torch.from_numpy(E[ix].astype("int64"));y=torch.from_numpy(Y[ix].astype("int64"))
    attr=torch.from_numpy(ATTR.astype("f"))
    freq=np.bincount(Y[ix],minlength=39);weights=torch.tensor(np.clip((max(1,freq.mean())/np.maximum(freq,1))**.35,.5,4),dtype=torch.float32)
    for ep in range(10):
        net.train();total=0.
        for st in range(0,len(z),256):
            b=order[st:st+256] if st else (order:=rng.permutation(len(z)))[:256]
            q,a,d=net(X[b],e[b]);err=e[b]!=y[b]
            # Learn true observed identity and phonological attributes,
            # then prompt-conditioned error evidence as a separate head.
            loss=F.cross_entropy(q,y[b],weight=weights)+.25*F.binary_cross_entropy_with_logits(a,attr[y[b]])
            loss=loss+.6*(F.binary_cross_entropy_with_logits(d,err.float(),reduction="none")*torch.where(err,3.,1.)).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();total+=float(loss.detach())*len(b)
        if ep in (0,4,9):emit("IDENTITY_EPOCH",mode=mode,epoch=ep+1,fit_positions=len(ix),loss=total/len(z))
    net.eval();out=[]
    with torch.inference_mode():
        for st in range(0,len(te),512):
            t=te[st:st+512];q,a,d=net(torch.from_numpy(v[st:st+512]),torch.from_numpy(E[t].astype("int64")))
            out.append(np.c_[q.softmax(1).numpy(),a.sigmoid().numpy(),d.sigmoid().numpy()])
    P=np.concatenate(out);assert P.shape==(len(te),40+ATTR.shape[1]) and np.isfinite(P).all()
    return P
def evidence(P,E):
    p=P[:,:39].copy();i=np.arange(len(E));can=p[i,E].copy();p[i,E]=-1
    order=np.argsort(-p,axis=1,kind="stable")[:,:3]
    val=np.take_along_axis(p,order,1);d=P[:,-1]
    attrs=P[:,39:-1];compat=np.exp(np.log(np.clip(np.where(ATTR[order]>0,attrs[:,None,:],1-attrs[:,None,:]),.001,1)).mean(2))
    ec=np.eye(39,dtype="f")[E]
    # All features derived from measured acoustic model outputs, not labels.
    feats=np.stack([np.c_[val[:,k],can,d,val[:,k]-can,val[:,k]-val[:,min(k+1,2)],compat[:,k],np.full(len(E),k),ec,np.eye(39,dtype="f")[order[:,k]]] for k in range(3)],axis=1)
    return order,val,d,compat,feats
def measure(s,alt,E,Y,S,t):
    event=E!=Y;good=event&(alt==Y);a=np.isfinite(s)&(s>=t);tp=int((a&good).sum());n=int(a.sum())
    return dict(tp=tp,fp=n-tp,alerts=n,precision=tp/n if n else None,recall=tp/max(1,int(event.sum())),clean_far=int((a&~event).sum())/max(1,int((~event).sum())),true_speakers=len(set(S[a&good])),wrong_alternative=int((a&event&~good).sum()))
def proto(A,E,Y,S,tr,te):
    """Fit clean and observed prototypes only on other speakers."""
    assert not set(S[tr])&set(S[te])
    sc=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler())
    x=sc.fit_transform(A[tr]).clip(-10,10).astype("f")
    z=sc.transform(A[te]).clip(-10,10).astype("f")
    out=[]
    for clean_only in (True,False):
        dist=np.empty((len(te),39),dtype="f")
        for k in range(39):
            mask=(Y[tr]==k)
            if clean_only:mask&=E[tr]==k
            v=x[mask]
            assert len(v)>=2,("prototype_support",k)
            mu=v.mean(0);var=.7*v.var(0)+.3
            for st in range(0,len(z),1024):
                q=z[st:st+1024]
                dist[st:st+len(q),k]=np.mean((q-mu)**2/var+np.log(var),axis=1)
        out.append(dist)
    return np.stack(out,axis=1)
def extra(P,Z,E,order):
    i=np.arange(len(E));rows=[]
    for k in range(order.shape[1]):
        alt=order[:,k]
        c=Z[i,:,E];a=Z[i,:,alt]
        rows.append(np.c_[c,a,c-a,Z.min(2),a-Z.min(2),c-Z.min(2),P[:,-1]])
    return np.stack(rows,axis=1)
def run(D):
    A,G,E,Y,S=[D[k] for k in ("A","G","E","Y","S")]
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert [len(set(S[i])) for i in (f,c,d)]==[12,6,6]
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    emit("IDENTITY_BANK",positions=[len(i) for i in (f,c,d)],errors=[int((E[i]!=Y[i]).sum()) for i in (f,c,d)],speakers=[12,6,6])
    # Reproduce the best low-FAR mixed arm and compare additional prototype evidence.
    for mode in ("mixed",):
        oof=np.full((len(f),40+ATTR.shape[1]),np.nan,dtype="f")
        zp=np.full((len(f),2,39),np.nan,dtype="f")
        for tr,va in GroupKFold(3).split(f,groups=S[f]):
            oof[va]=train_predict(A,G,E,Y,S,f[tr],f[va],mode)
            zp[va]=proto(A,E,Y,S,f[tr],f[va])
        assert np.isfinite(zp).all()
        assert np.isfinite(oof).all()
        P=train_predict(A,G,E,Y,S,f,np.r_[c,d],mode);cp,dp=np.split(P,[len(c)])
        fa,fv,fd,fc,fx=evidence(oof,E[f]);ca,cv,cd,cc,cx=evidence(cp,E[c]);da,dv,dd,dc,dx=evidence(dp,E[d])
        zc,zd=np.split(proto(A,E,Y,S,f,np.r_[c,d]),[len(c)])
        fx0,cx0,dx0=fx,cx,dx
        fx=np.concatenate((fx,extra(oof,zp,E[f],fa)),axis=2)
        cx=np.concatenate((cx,extra(cp,zc,E[c],ca)),axis=2)
        dx=np.concatenate((dx,extra(dp,zd,E[d],da)),axis=2)
        truth=(fa==Y[f,None])&(E[f,None]!=Y[f,None]);assert truth.any()
        def report(name,cs,ds):
            ci=cs.argmax(1);di=ds.argmax(1);altc=ca[np.arange(len(c)),ci];altd=da[np.arange(len(d)),di]
            u=cs[np.arange(len(c)),ci];v=ds[np.arange(len(d)),di]
            ce=E[c]!=Y[c];de=E[d]!=Y[d];cy=ce&(altc==Y[c]);dy=de&(altd==Y[d])
            policies={}
            for k,pr,rr,far,obj in [("stage1",.60,.60,.05,"recall"),("strict",.95,.60,.002,"recall"),("recall50",0.,.5,1.,"precision"),("recall60",0.,.6,1.,"precision"),("far002",0.,0.,.002,"recall")]:
                t=select_threshold(u,cy,ce,ce.astype(int),S[c],pr,rr,far,objective=obj,wilson_min=.8 if k=="strict" else 0.)
                policies[k]=None if t is None else dict(threshold=t,cal=measure(u,altc,E[c],Y[c],S[c],t),dev=measure(v,altd,E[d],Y[d],S[d],t))
            emit("IDENTITY_RESULT",mode=mode,arm=name,ap=float(average_precision_score(dy,v)),dev_identity=float((dp[:,:39].argmax(1)==Y[d]).mean()),dev_top3_error_ceiling=float(((da==Y[d,None]).any(1)&de).sum()/de.sum()),policies=policies,release_approved=False)
        # Prior mixed LR and HGB controls, identical features and hyperparameters.
        def evaluate(name,m,Fx,Cx,Dx,weights=None):
            x=Fx.reshape(-1,Fx.shape[2]);y=truth.ravel()
            if weights is None:m.fit(x,y)
            elif isinstance(m,HistGradientBoostingClassifier):m.fit(x,y,sample_weight=weights)
            else:m.fit(x,y,logisticregression__sample_weight=weights)
            a=m.predict_proba(Cx.reshape(-1,Cx.shape[2]))[:,1].reshape(len(c),3)
            b=m.predict_proba(Dx.reshape(-1,Dx.shape[2]))[:,1].reshape(len(d),3)
            report(name,a,b)
        def lr():return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
        def hb():return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=6,random_state=762)
        evaluate("mixed_lr_control",lr(),fx0,cx0,dx0)
        evaluate("mixed_hgb_control",hb(),fx0,cx0,dx0)
        evaluate("prototype_lr",lr(),fx,cx,dx)
        evaluate("prototype_hgb",hb(),fx,cx,dx)
        # Give stronger weight to genuinely difficult clean examples and
        # incorrect alternatives of real errors. All weights fit-speaker only.
        clean=np.repeat(E[f]==Y[f],3);y=truth.ravel()
        raw=(fv*fd[:,None]).ravel();hard=(raw>=np.quantile(raw[clean],.9))&clean
        wrong=(~clean)&(~y)
        for name,w in [("clean_tail",np.where(hard,6.,1.)),("wrong_alt",np.where(wrong,4.,1.)),("joint_tail",np.where(hard,6.,np.where(wrong,4.,1.))),("recall_weight",np.where(y,3.,1.))]:
            evaluate(name+"_lr",lr(),fx,cx,dx,w)
            evaluate(name+"_hgb",hb(),fx,cx,dx,w)
    emit("IDENTITY_TERMINAL",comparisons=12,release_approved=False,scope="same 12/6/6 reused speaker cohort; prototype evidence and hard-negative weights from fit only; matched substitutions")
def selftest():
    net=Identity(12).eval();x=torch.zeros(3,12)
    q,a,d=net(x,torch.tensor([0,1,2]));assert q.shape==(3,39) and a.shape==(3,ATTR.shape[1]) and d.shape==(3,)
    assert torch.equal(q[0],q[1])
    P=np.c_[q.detach().softmax(1).numpy(),a.detach().sigmoid().numpy(),d.detach().sigmoid().numpy()]
    order,val,det,compat,feat=evidence(P,np.arange(3));assert order.shape==(3,3) and not (order==np.arange(3)[:,None]).any() and np.isfinite(feat).all()
    zz=np.ones((3,2,39),dtype="f");assert extra(P,zz,np.arange(3),order).shape==(3,3,13)
    emit("IDENTITY_SELFTEST",status="passed")
if __name__=="__main__":
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");args=p.parse_args();selftest()
    if not args.selftest:
        with tempfile.TemporaryDirectory(prefix="identity12-") as w:run(collect(Path(w)))
