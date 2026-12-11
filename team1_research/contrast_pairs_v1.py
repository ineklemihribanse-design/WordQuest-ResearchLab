"""Cross-speaker reference-pair verifier; full matched physical acoustic bank.
No prompt input to embedding. Fit-only pairs and reference exemplars.
Research only, no recordings, checkpoints or row outputs exported.
"""
import argparse,json,tempfile,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from full_l2_target_experts import collect
from learner_boundary_experts import SPLIT
from physical_multiscale import ATTR
from identity13 import measure
from verifier_thresholds import select_threshold
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
MODES=("siamese_bce","contrast_margin","triplet","phonology_hard","speaker_adversarial","speaker_adv_hard")
class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -.2*g
class PairNet(nn.Module):
    def __init__(self,n,ns):
        super().__init__();self.enc=nn.Sequential(nn.Linear(n,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.12),nn.Linear(160,64))
        self.phone=nn.Linear(64,39);self.attr=nn.Linear(64,ATTR.shape[1]);self.same=nn.Sequential(nn.Linear(128,48),nn.GELU(),nn.Linear(48,1))
        self.speaker=nn.Linear(64,ns)
    def embed(self,x):return F.normalize(self.enc(x),dim=1)
    def pair(self,a,b):return self.same(torch.cat([(a-b).abs(),a*b],1)).flatten()
def train_predict(D,tr,te,mode):
    A,G,E,Y,S,H=[D[k] for k in ("A","G","E","Y","S","H")];assert not set(S[tr])&set(S[te])
    assert not set(H[tr])&set(H[te])
    rng=np.random.default_rng(762);torch.manual_seed(762)
    sc=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler())
    x=sc.fit_transform(np.concatenate([A[tr],G[tr]])).clip(-12,12).astype("f")
    z=sc.transform(A[te]).clip(-12,12).astype("f")
    y=Y[tr].astype(int);e=E[tr].astype(int);sp=S[tr];speakers,si=np.unique(sp,return_inverse=True);N=len(tr)
    groups={k:np.flatnonzero(y==k) for k in range(39)};assert min(map(len,groups.values()))>=2
    pairbank={(k,i):v[si[v]!=i] for k,v in groups.items() for i in range(len(speakers))}
    assert all(len(v) for v in pairbank.values())
    cleanbank={(k,i):v[e[v]==k] for (k,i),v in pairbank.items()}
    attr=np.asarray(ATTR,dtype="f");neighbors=np.argsort(np.abs(attr[:,None]-attr[None,:]).sum(2)+100*np.eye(39),axis=1)[:,:6]
    net=PairNet(x.shape[1],len(speakers));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    X=torch.from_numpy(x);Yt=torch.from_numpy(y);AT=torch.from_numpy(attr);ST=torch.from_numpy(si)
    freq=np.bincount(y,minlength=39);weights=torch.tensor(np.clip((freq.mean()/freq)**.25,.5,4),dtype=torch.float32)
    for ep in range(8):
        net.train();losses=[]
        order=rng.permutation(N)
        for st in range(0,N,256):
            j=order[st:st+256];pos=[];neg=[]
            for i in j:
                k=y[i];s=si[i];v=cleanbank[k,s]
                pos.append(rng.choice(v if len(v) else pairbank[k,s]))
                if mode in ("phonology_hard","speaker_adv_hard"):
                    alt=e[i] if e[i]!=k and rng.random()<.6 else rng.choice(neighbors[k])
                else:
                    alt=int(rng.integers(38));alt+=int(alt>=k)
                neg.append(rng.choice(pairbank[int(alt),s]))
            pos=np.asarray(pos);neg=np.asarray(neg)
            # Random manual/automatic fit boundary only. Held query always auto.
            aa=net.embed(X[j+N*rng.integers(2,size=len(j))]);bb=net.embed(X[pos+N*rng.integers(2,size=len(j))]);cc=net.embed(X[neg+N*rng.integers(2,size=len(j))])
            p=net.pair(aa,bb);q=net.pair(aa,cc)
            loss=F.cross_entropy(net.phone(aa)*12,Yt[j],weight=weights)+.25*F.binary_cross_entropy_with_logits(net.attr(aa),AT[Yt[j]])
            pair=F.softplus(-p).mean()+F.softplus(q).mean()
            d1=(aa-bb).square().sum(1);d2=(aa-cc).square().sum(1)
            if mode=="contrast_margin":pair=pair+.5*(d1+F.relu(.9-d2)).mean()
            elif mode=="triplet":pair=pair+.8*F.relu(d1-d2+.35).mean()
            elif mode in ("phonology_hard","speaker_adv_hard"):pair=pair+.8*F.softplus(q-p+.5).mean()
            loss=loss+.7*pair
            if mode.startswith("speaker_adv"):loss=loss+.4*F.cross_entropy(net.speaker(Reverse.apply(aa)),ST[j])
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();losses.append(float(loss.detach()))
        if ep in (0,7):emit("CONTRAST_EPOCH",mode=mode,epoch=ep+1,positions=N,loss=float(np.mean(losses)))
    net.eval()
    with torch.inference_mode():
        def emb(v):return torch.cat([net.embed(t) for t in torch.from_numpy(v).split(1024)])
        ref=emb(x[N:]);query=emb(z)
        logits=net.phone(query)*12;prob=logits.softmax(1).numpy()
        # Fixed balanced reference bank of clean and observed examples. Equal
        # per-speaker quota, selected using fitting data only.
        sims=[]
        for clean in (True,False):
            mat=[]
            for k in range(39):
                ix=[]
                for i in range(len(speakers)):
                    v=np.flatnonzero((y==k)&(si==i)&((e==k) if clean else np.ones(N,bool)))
                    if len(v):ix.extend(rng.choice(v,min(4,len(v)),replace=False))
                assert ix
                r=ref[np.asarray(ix)];vals=[]
                for a in query.split(256):
                    # Actual trained Siamese comparison, not a centroid-only proxy.
                    A1=a[:,None,:].expand(len(a),len(r),64).reshape(-1,64);B1=r[None,:,:].expand(len(a),len(r),64).reshape(-1,64)
                    pair=net.pair(A1,B1).reshape(len(a),len(r))
                    vals.append(pair.topk(min(3,len(r)),1).values.mean(1))
                mat.append(torch.cat(vals).numpy())
            sims.append(np.stack(mat,axis=1))
    return np.stack([prob,*sims],axis=1).astype("f")
def evidence(P,E):
    p,cl,ob=P[:,0],P[:,1],P[:,2];i=np.arange(len(E))
    # Union of discriminative and reference retrieval candidates, 8 alternatives.
    rank=np.argsort(-p,axis=1);r2=np.argsort(-ob,axis=1);r3=np.argsort(-cl,axis=1);order=[]
    for j in i:
        k=[]
        for a in np.r_[rank[j,:5],r2[j,:5],r3[j]]:
            if a!=E[j] and a not in k:k.append(int(a))
            if len(k)==8:break
        order.append(k)
    a=np.asarray(order);eye=np.eye(39,dtype="f");rows=[]
    for k in range(8):
        v=a[:,k];rows.append(np.c_[p[i,v],p[i,E],cl[i,v],cl[i,E],ob[i,v],ob[i,E],cl[i,v]-cl[i,E],ob[i,v]-ob[i,E],p[i,v]-p[i,E],np.full(len(E),k),eye[E],eye[v]])
    X=np.stack(rows,1)
    # Score is a ranking proxy, not a calibrated probability.
    raw=p[i[:,None],a]*torch.sigmoid(torch.tensor(X[:,:,6]+X[:,:,7])).numpy()
    assert np.isfinite(X).all() and a.shape==(len(E),8)
    return a,X,raw
def run(D):
    E,Y,S=[D[k] for k in ("E","Y","S")];part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert [len(set(S[i])) for i in (f,c,d)]==[12,6,6]
    emit("CONTRAST_BANK",positions=[len(i) for i in (f,c,d)],errors=[int((E[i]!=Y[i]).sum()) for i in (f,c,d)],speakers=[12,6,6])
    for mode in MODES:
        oof=np.full((len(f),3,39),np.nan,dtype="f")
        for tr,va in GroupKFold(3).split(f,groups=S[f]):
            oof[va]=train_predict(D,f[tr],f[va],mode)
        assert np.isfinite(oof).all()
        P=train_predict(D,f,np.r_[c,d],mode);pc,pd=np.split(P,[len(c)])
        fa,fx,fr=evidence(oof,E[f]);ca,cx,cr=evidence(pc,E[c]);da,dx,dr=evidence(pd,E[d]);truth=(fa==Y[f,None])&(E[f,None]!=Y[f,None])
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=350))
        model.fit(fx.reshape(-1,fx.shape[-1]),truth.ravel())
        for name,cs,ds in (("direct",cr,dr),("crossfit_lr",model.predict_proba(cx.reshape(-1,cx.shape[-1]))[:,1].reshape(len(c),8),model.predict_proba(dx.reshape(-1,dx.shape[-1]))[:,1].reshape(len(d),8))):
            ci=cs.argmax(1);di=ds.argmax(1);u=cs[np.arange(len(c)),ci];v=ds[np.arange(len(d)),di];ac=ca[np.arange(len(c)),ci];ad=da[np.arange(len(d)),di]
            ce=E[c]!=Y[c];de=E[d]!=Y[d];cy=ce&(ac==Y[c]);dy=de&(ad==Y[d]);out={}
            for key,pr,rr,far,obj in (("strict",.95,.60,.002,"recall"),("stage1",.8,.15,.002,"recall"),("far002",0.,0.,.002,"recall"),("recall50",0.,.5,1.,"precision"),("recall70",0.,.7,1.,"precision")):
                t=select_threshold(u,cy,ce,ce.astype(int),S[c],pr,rr,far,objective=obj,wilson_min=.8 if key=="strict" else 0.)
                out[key]=None if t is None else dict(threshold=t,cal=measure(u,ac,E[c],Y[c],S[c],t),dev=measure(v,ad,E[d],Y[d],S[d],t))
            emit("CONTRAST_RESULT",arm=mode+"_"+name,ap=float(average_precision_score(dy,v)),dev_identity=float((pd[:,0].argmax(1)==Y[d]).mean()),dev_candidate_ceiling=float(((da==Y[d,None]).any(1)&de).sum()/de.sum()),policies=out,release_approved=False)
    emit("CONTRAST_TERMINAL",comparisons=12,scope="physical features; 24 reused L2 speakers, substitution only; six actual pair training objectives x two scoring policies",release_approved=False)
def selftest():
    m=PairNet(10,3).eval();a=m.embed(torch.randn(4,10));assert torch.allclose(m.pair(a,a),m.pair(a,a))
    P=np.random.default_rng(762).random((4,3,39)).astype("f");order,X,R=evidence(P,np.arange(4));assert order.shape==(4,8) and not (order==np.arange(4)[:,None]).any() and np.isfinite(R).all()
    emit("CONTRAST_SELFTEST",passed=True)
if __name__=="__main__":
    torch.set_num_threads(2);p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");a=p.parse_args();selftest()
    if not a.selftest:
        with tempfile.TemporaryDirectory(prefix="contrast-pairs-") as w:run(collect(Path(w)))
