import os,json,joblib,math,copy
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
torch.set_num_threads(2);torch.manual_seed(762);rng=np.random.default_rng(762)
from scipy import sparse
arm="two-stage"
paths=sorted(Path("shards").glob("*/fusion-bank-shard.joblib"))
assert len(paths)==9, f"expected 9 complete shards, got {len(paths)}"
manifest=[json.loads(p.with_name("fusion-bank-shard.json").read_text()) for p in paths]
assert len({(m["part"],m["index"]) for m in manifest})==9
assert all(m["source_sha"]=="8adb54d4f0c3ac386211b272f4f2af3830505cf3" for m in manifest)
assert len({m["aux_hash"] for m in manifest})==1
counts=manifest[0]["counts"];inventory=manifest[0]["inventory"]
assert all(m["counts"]==counts and m["inventory"]==inventory for m in manifest)
for part,total in (("fit",4),("calibration",2),("development",3)):
    ms=[m for m in manifest if m["part"]==part]
    assert {m["index"] for m in ms}==set(range(total)) and all(m["total"]==total for m in ms)
    ids=[i for m in ms for i in m["selected_ids"]]
    assert sorted(ids)==list(range(counts[part])),(part,len(ids),counts[part])
print("FUSION_SHARDS_VALIDATED",json.dumps(counts),flush=True)
base={"kind","expected","alternative","previous","next","gap","pos","aligned"}
def included(name):
    k=name.split('=',1)[0]
    common=k in base or k.endswith(("_available","_mass","_exp","_alt","_blank")) and not ("raw_" in k or k.startswith(("can_","lora_")))
    if arm=="raw-temporal":return common or "_raw_" in k or "_temporal" in k or "_logprob" in k
    if arm=="auxiliary-evidence":return common or k.startswith(("can_","err","attr","boundary","lora_"))
    if arm=="physical-evidence":return common or k.startswith("phys")
    if arm=="edit-path-evidence":return common or k.endswith("_ctc_delta")
    return True
# Build common column vocabulary from fit only; unknown calibration/dev
# categories are ignored. Load only one shard at a time.
feature_names=set()
for p,m in zip(paths,manifest):
    if m["part"]!="fit":continue
    z=joblib.load(p);feature_names.update(n for n in z["feature_names"] if included(n));del z
names=sorted(feature_names);lookup={n:i for i,n in enumerate(names)};assert names
def load_part(part):
    groups=[];mat=[]
    for p,m in zip(paths,manifest):
        if m["part"]!=part:continue
        z=joblib.load(p);assert z["meta"]==m and z["X"].shape[0]==40*len(z["groups"])
        old=np.array([i for i,n in enumerate(z["feature_names"]) if n in lookup]);new=np.array([lookup[z["feature_names"][i]] for i in old])
        co=z["X"][:,old].tocoo()
        x=sparse.csr_matrix((co.data,(co.row,new[co.col])),shape=(co.shape[0],len(names)),dtype=np.float32)
        rs=z["groups"]
        if part=="fit":
            good=np.array([i for i,r in enumerate(rs) if r["target"]>=0 and not r["ambiguous"]],dtype=np.int64)
            x=x[(good[:,None]*40+np.arange(40)).ravel()];rs=[rs[i] for i in good]
        mat.append(x);groups.extend(rs);del z,co,x
    X=sparse.vstack(mat,format="csr",dtype=np.float32)
    assert X.shape==(40*len(groups),len(names))
    return groups,X
fit,X=load_part("fit");assert len(fit)>1000
Y=np.array([r["target"] for r in fit])
assert set(Y)<=set(range(40))
S=np.array([r["sp"] for r in fit])
assert len(set(S))==4
assert all(r["target"]>=0 and not r["ambiguous"] for r in fit)
phone_ids={p:i+1 for i,p in enumerate(inventory)}
def phones(rs):
    return torch.tensor([phone_ids.get(r["options"][0][2],0) for r in rs],dtype=torch.long)
def gaps(rs):
    return torch.tensor([r["g"]=="gap" for r in rs],dtype=torch.bool)
scale=StandardScaler(with_mean=False).fit(X)
mean=scale.mean_.astype(np.float32);std=scale.scale_.astype(np.float32)
def batch_tensor(mat,ids):
    rows=(np.asarray(ids)[:,None]*40+np.arange(40)).ravel()
    a=mat[rows].toarray();a-=mean;a/=std
    return torch.from_numpy(a.reshape(len(ids),40,-1))
source={"counts":counts}
# A candidate ranker has no canonical competitor in its conditional
# softmax. A distinct detector decides whether any error is present.
class TwoStage(nn.Module):
    def __init__(self,d):
        super().__init__()
        drop=.30 if arm=="regularized" else .12
        width=64 if arm=="regularized" else 96
        def encoder():return nn.Sequential(nn.Linear(d,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(drop),nn.Linear(width,48),nn.GELU())
        self.enc=encoder()
        self.det_enc=encoder() if arm=="separate-heads" else None
        self.rank=nn.Linear(48,1);self.rank_gap=nn.Linear(48,1);self.rank_del=nn.Linear(48,1)
        self.det=nn.Sequential(nn.Linear(48*3+1,64),nn.GELU(),nn.Dropout(drop),nn.Linear(64,1))
        self.det_gap=nn.Sequential(nn.Linear(48*3+1,48),nn.GELU(),nn.Linear(48,1))
        self.context=nn.MultiheadAttention(48,4,dropout=drop,batch_first=True) if arm=="list-context" else None
        self.phone=nn.Embedding(40,48) if arm=="phone-experts" else None
        self.phone_gate=nn.Linear(48,48) if self.phone is not None else None
    def forward(self,x,g,p):
        h=self.enc(x)
        if self.context is not None:
            q,_=self.context(h,h,h,need_weights=False);h=h+q
        if self.phone is not None:
            gate=1.+.5*torch.tanh(self.phone_gate(self.phone(p)))
            h=h*gate[:,None,:]
        d=self.det_enc(x) if self.det_enc is not None else h
        alt=d[:,1:];can=d[:,0];pool=torch.cat([can,alt.mean(1),alt.max(1).values-can,g.float()[:,None]],dim=1)
        det=self.det(pool).squeeze(1)
        q=self.rank(h[:,1:]).squeeze(-1)
        if arm=="type-experts":
            det=torch.where(g,self.det_gap(pool).squeeze(1),det)
            q=torch.where(g[:,None],self.rank_gap(h[:,1:]).squeeze(-1),q)
            # Slot alternative #1 is deletion, alternatives #2..39 substitutions.
            q=torch.cat([torch.where(g[:,None],q[:,:1],self.rank_del(h[:,1:2]).squeeze(-1)),q[:,1:]],1)
        return det,q,h
gap=gaps(fit);ph=phones(fit);ty=torch.from_numpy(Y)
def train_one(train_idx,seed):
    torch.manual_seed(seed);local_rng=np.random.default_rng(seed)
    net=TwoStage(X.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.06 if arm=="regularized" else .012)
    y=Y[train_idx]!=0;assert y.any() and (~y).any()
    ratio=float((~y).sum()/y.sum())
    sp_counts=Counter(S[train_idx]);sp_pos=Counter(S[train_idx][y])
    history=[];epochs=10 if arm=="regularized" else 14
    for ep in range(epochs):
        net.train();losses=[];d_losses=[];r_losses=[]
        for ids in np.array_split(local_rng.permutation(train_idx),math.ceil(len(train_idx)/64)):
            xb=batch_tensor(X,ids);target=ty[ids];positive=target>0
            d,q,h=net(xb,gap[ids],ph[ids]);yf=positive.float()
            pw=min(8.,max(2.,ratio*.45)) if arm=="balanced-detection" else 2.5
            if arm=="recall-constraint":pw=min(12.,max(4.,ratio*.8))
            raw=F.binary_cross_entropy_with_logits(d,yf,reduction="none")
            weight=torch.where(positive,pw,1.)
            if arm=="focal-detection":
                pt=torch.where(positive,d.sigmoid(),1-d.sigmoid());weight=weight*(1-pt.detach())**2
            if arm=="hard-mining":
                with torch.no_grad():
                    err=torch.where(positive,1-d.sigmoid(),d.sigmoid())
                    weight=weight*(1+8*err**2)
            if arm=="speaker-balanced":
                weight=weight*torch.tensor([len(train_idx)/(len(sp_counts)*sp_counts[S[i]]) for i in ids],dtype=torch.float32)
                if positive.any():
                    mult=torch.tensor([float(y.sum())/(len(sp_pos)*max(1,sp_pos[S[i]])) for i in ids],dtype=torch.float32)
                    weight=torch.where(positive,weight*mult,weight)
            dl=(raw*weight).mean()
            if arm=="pairwise-auc" and positive.any() and (~positive).any():
                dp=d[positive];dn=d[~positive];hard=dn.topk(min(16,len(dn))).values
                dl=dl+.8*F.softplus(hard[None,:]-dp[:,None]+.5).mean()
            if arm=="recall-constraint" and positive.any():
                # Differentiable recall proxy at logit zero; not a formal guarantee.
                dl=dl+3*F.relu(.80-d[positive].sigmoid().mean())**2
            if arm=="canonical-margin":
                # Explicit signed margin between canonical acceptance and error evidence.
                dl=dl+.6*F.relu(1.25-(2*yf-1)*d).mean()
            rl=q.sum()*0
            if positive.any():
                qp=q[positive];yp=target[positive]-1
                rl=F.cross_entropy(qp,yp)
                if arm=="pairwise-ranking":
                    true=qp.gather(1,yp[:,None]);mask=F.one_hot(yp,39).bool();wrong=qp.masked_fill(mask,-1e9).topk(5,dim=1).values
                    rl=rl+.7*F.softplus(wrong-true+.75).mean()
                if arm=="contrastive-ranking":
                    hp=F.normalize(h[positive,1:],dim=-1);ref=hp[torch.arange(len(yp)),yp]
                    # Compare each observed candidate to true candidate embedding,
                    # with detached positive anchor and non-self alternatives.
                    sim=(hp*ref.detach()[:,None,:]).sum(-1);neg=sim.masked_fill(F.one_hot(yp,39).bool(),-1e9).topk(5,dim=1).values
                    rl=rl+.5*F.relu(neg-.35).mean()
                if arm=="type-experts":
                    # Balance rare insertion and deletion diagnoses within error groups.
                    kinds=torch.where(gap[ids][positive],2,torch.where(yp==0,1,0))
                    ce=F.cross_entropy(qp,yp,reduction="none")
                    rl=(ce*torch.where(kinds==2,2.5,torch.where(kinds==1,1.5,1.))).mean()
            loss=dl+1.2*rl
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            losses.append(float(loss.detach()));d_losses.append(float(dl.detach()));r_losses.append(float(rl.detach()))
        rec=dict(epoch=ep+1,loss=float(np.mean(losses)),detection_loss=float(np.mean(d_losses)),conditional_rank_loss=float(np.mean(r_losses)),updates=len(losses))
        history.append(rec)
        if ep%3==2 or ep==epochs-1:print("FUSION_V3_EPOCH",arm,seed,json.dumps(rec),flush=True)
    net.eval();return net,history

# Reproduce the candidate generator, then cross-fit only on fit speakers.
# No held cal/dev labels are used by the base or verifier fitting.
def emit(tag,**r):print(tag,json.dumps(r,allow_nan=False),flush=True)
def set_scale(mat):
    global mean,std
    sc=StandardScaler(with_mean=False).fit(mat)
    mean=sc.mean_.astype(np.float32);std=sc.scale_.astype(np.float32)
def grouped_rows(ix):return (np.asarray(ix)[:,None]*40+np.arange(40)).ravel()
def evidence(net,rs,mat,ids):
    g=gaps(rs);p=phones(rs);out=[]
    with torch.inference_mode():
        for st in range(0,len(ids),64):
            jj=np.asarray(ids[st:st+64]);x=batch_tensor(mat,jj)
            d,q,_=net(x,g[jj],p[jj]);logits=q.numpy();prob=q.softmax(1).numpy()
            for i,j in enumerate(jj):
                order=np.argsort(-logits[i],kind="stable")[:5]
                top=logits[i,order];can=x[i,0].numpy()
                # Keep five alternatives per location, even if the top-one is wrong.
                # Raw feature values are reconstructed to reduce fold-scaling mismatch.
                rows=[]
                for rank,k in enumerate(order):
                    alt=x[i,k+1].numpy()
                    z=np.r_[float(d[i].sigmoid()),float(prob[i,k]),float(d[i]),top[0]-top[1],top[0]-top[2],
                      float(-(prob[i]*np.log(prob[i].clip(1e-9,1))).sum()),float(g[j]),float(p[j]),float(k),alt,can,alt-can,
                      float(rank),float(top[0]-logits[i,k]),alt*std+mean,can*std+mean,(alt-can)*std].astype("f")
                    assert np.isfinite(z).all()
                    rows.append((rs[j]["options"][k+1],z))
                out.append(rows)
    assert len(out)==len(ids)
    return out
N=len(fit);oof=[None]*N
for fold,sp in enumerate(sorted(set(S))):
    tr=np.flatnonzero(S!=sp);va=np.flatnonzero(S==sp)
    assert not set(S[tr])&set(S[va])
    set_scale(X[grouped_rows(tr)])
    net,_=train_one(tr,762+fold)
    for j,r in zip(va,evidence(net,fit,X,va)):oof[j]=r
    emit("CLEAN_NORM_OOF_FOLD",fold=fold,fit=len(tr),held=len(va))
    del net
assert all(v is not None for v in oof)
set_scale(X);net,_=train_one(np.arange(N),762);del X
cal,cx=load_part("calibration");cp=evidence(net,cal,cx,np.arange(len(cal)));del cx
dev,dx=load_part("development");dp=evidence(net,dev,dx,np.arange(len(dev)));del dx,net
assert not(set(S)&{r["sp"] for r in cal}) and not(set(S)&{r["sp"] for r in dev}) and not({r["sp"] for r in cal}&{r["sp"] for r in dev})
def unpack(rs,ps):
    X=np.asarray([[z for a,z in v] for v in ps],dtype="f")
    gold=[set(r["gold"]) for r in rs]
    Y=np.array([[a in b for a,z in v] for v,b in zip(ps,gold)],bool)
    E=np.array([bool(b) for b in gold]);G=np.array([len(b) for b in gold]);S=np.array([r["sp"] for r in rs])
    return X,Y,E,G,S
F,Yf,Ef,Gf,Sf=unpack(fit,oof);C,Yc,Ec,Gc,Sc=unpack(cal,cp);D,Yd,Ed,Gd,Sd=unpack(dev,dp)
assert F.shape[1]==5 and np.all(Yf<=Ef[:,None])
from verifier_thresholds import select_threshold
def measure(score,y,e,g,sp,t):
    a=np.isfinite(score)&(score>=t);tp=int((a&y).sum());n=int(a.sum())
    return dict(tp=tp,fp=n-tp,alerts=n,gold=int(g.sum()),precision=tp/n if n else None,recall=tp/max(1,int(g.sum())),clean_far=int((a&~e).sum())/max(1,int((~e).sum())),true_speakers=len(set(sp[a&y])),wrong_alternative=int((a&e&~y).sum()),false_clean=int((a&~e).sum()))
def report(name,cs,ds,ck,dk):
    cy=Yc[np.arange(len(C)),ck];dy=Yd[np.arange(len(D)),dk]
    res={}
    for key,p,r,far,obj in [("stage1",.60,.60,.05,"recall"),("stage2",.80,.60,.02,"recall"),("strict",.95,.60,.002,"recall"),("recall50",0.,.5,1.,"precision"),("recall65",0.,.65,1.,"precision"),("far002",0.,0.,.002,"recall"),("far005",0.,0.,.005,"recall")]:
        t=select_threshold(cs,cy,Ec,Gc,Sc,p,r,far,objective=obj,wilson_min=.8 if key=="strict" else 0.)
        res[key]=None if t is None else dict(threshold=t,cal=measure(cs,cy,Ec,Gc,Sc,t),dev=measure(ds,dy,Ed,Gd,Sd,t))
    emit("CLEAN_NORM_RESULT",arm=name,ap=float(average_precision_score(dy,ds)),chosen_exact_ceiling=float(dy.sum()/Gd.sum()),policies=res,release_approved=False)
def ceiling(y,g):
    return {str(k):float(y[:,:k].any(1).sum()/g.sum()) for k in (1,2,3,5)}
emit("CLEAN_NORM_CEILING",fit=ceiling(Yf,Gf),cal=ceiling(Yc,Gc),dev=ceiling(Yd,Gd),fit_speakers=len(set(Sf)),source_run=48244088733)

# Clean-normal profiles: fit speakers only, per phone/gap shrinkage.
# The raw columns are not derived from held labels or gold spans.
from sklearn.covariance import LedoitWolf
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from scipy.special import logsumexp
n=len(names);v4dim=9+3*n;rawstart=v4dim+2
assert F.shape[2]==rawstart+3*n
# Select continuous canonical acoustic/physical/temporal features.
# Exclude one-hot phone strings, availability indicators and alternative-only columns.
ix=np.array([i for i,k in enumerate(names) if "=" not in k and any(t in k for t in ("phys","raw_","temporal","logprob","_mass","_exp","_blank","boundary","attr","_ctc_delta")) and not k.endswith("_available")],dtype=int)
assert len(ix)>=8
# Stable selection using fit canonical variance only; cap covariance size.
can=lambda Z:Z[:,0,rawstart+n+ix]
rawf=can(F);variance=np.var(rawf,axis=0)
ix=ix[np.argsort(-variance,kind="stable")[:min(80,len(ix))]]
A,B,H=can(F),can(C),can(D)
assert np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(H).all()
pf=F[:,0,7].astype(int);pc=C[:,0,7].astype(int);pd=D[:,0,7].astype(int)
gf=F[:,0,6].astype(bool);gc=C[:,0,6].astype(bool);gd=D[:,0,6].astype(bool)
key=lambda p,g:np.where(g,0,p+1)
kf,kc,kd=key(pf,gf),key(pc,gc),key(pd,gd)
def fit_profile(x,k,clean):
    assert clean.sum()>100
    u=x[clean];med=np.median(u,0);scale=np.maximum(1.4826*np.median(abs(u-med),0),np.maximum(u.std(0)*.1,1e-5))
    z=np.clip((u-med)/scale,-12,12)
    proj=PCA(n_components=min(24,z.shape[1],len(z)-1),random_state=762).fit(z)
    v=proj.transform(z);glob=LedoitWolf().fit(v);profiles={}
    for i in sorted(set(k)):
        y=z[k[clean]==i];m=len(y)
        if m<15:continue
        # Partial pooling toward global reference prevents tiny phone groups
        # from acquiring implausibly narrow normal regions.
        alpha=m/(m+80.);mu=alpha*np.median(y,0);sig=np.maximum(.15,alpha*np.mean((y-mu)**2,0)+(1-alpha)*np.mean(z*z,0))
        vv=proj.transform(y);cov=LedoitWolf().fit(vv);loc=alpha*cov.location_+(1-alpha)*glob.location_
        precision=np.linalg.inv(alpha*cov.covariance_+(1-alpha)*glob.covariance_+1e-3*np.eye(v.shape[1]))
        # Actual one-class boundary; capped clean subsample selected without errors.
        rr=np.random.default_rng(762+i);sub=vv[rr.choice(m,min(m,800),replace=False)]
        svm=OneClassSVM(nu=.05,gamma="scale").fit(sub)
        profiles[i]=(mu,sig,loc,precision,svm,m)
    return med,scale,proj,glob,profiles
def profile_features(model,x,k):
    med,scale,proj,glob,profiles=model
    z=np.clip((x-med)/scale,-12,12);v=proj.transform(z);d=v-glob.location_
    g=np.einsum("ij,jk,ik->i",d,glob.precision_,d)/v.shape[1]
    out=np.c_[np.mean(abs(z),1),np.max(abs(z),1),g,np.mean(z*z,1),g,np.zeros(len(z)),np.zeros(len(z))].astype("f")
    for i,(mu,sig,loc,precision,svm,m) in profiles.items():
        mask=k==i;zz=z[mask]-mu;vv=v[mask]-loc
        if not mask.any():continue
        out[mask,3]=np.mean(zz*zz/sig,1);out[mask,4]=np.einsum("ij,jk,ik->i",vv,precision,vv)/v.shape[1]
        out[mask,5]=-svm.decision_function(v[mask]);out[mask,6]=np.log1p(m)
    assert np.isfinite(out).all()
    return out
AF=np.zeros((len(F),7),"f")
for sp in sorted(set(Sf)):
    tr=Sf!=sp;va=~tr
    AF[va]=profile_features(fit_profile(A[tr],kf[tr],~Ef[tr]),A[va],kf[va])
profile=fit_profile(A,kf,~Ef);AC=profile_features(profile,B,kc);AD=profile_features(profile,H,kd)
emit("CLEAN_NORM_PROFILE",features=len(ix),phone_gap_profiles=len(profile[-1]),fit_clean=int((~Ef).sum()),fit_speakers=len(set(Sf)),scope="speaker cross-fit normality features, no dev fitting")
# Group context: model's original probabilities, candidate disagreement,
# clean-normality, and a bounded raw acoustic subset.
def feat(Z,N,mode):
    a=Z[:,:,:11] if mode=="summary" else np.concatenate([Z[:,:,:9],Z[:,:,v4dim:v4dim+2],Z[:,:,rawstart+ix],Z[:,:,rawstart+n+ix],Z[:,:,rawstart+2*n+ix]],2)
    prob=Z[:,:,0]*Z[:,:,1]
    group=np.c_[prob.max(1),prob.mean(1),np.sort(prob,axis=1)[:,-1]-np.sort(prob,axis=1)[:,-2]]
    return np.concatenate([a,np.repeat(group[:,None,:],5,axis=1),np.repeat(N[:,None,:],5,axis=1)],2).astype("f")
def report_matrix(tag,cc,dd):
    ci=cc.argmax(1);di=dd.argmax(1)
    report(tag,cc[np.arange(len(C)),ci],dd[np.arange(len(D)),di],ci,di)
bc=C[:,:,0]*C[:,:,1];bd=D[:,:,0]*D[:,:,1]
report_matrix("reference_product",bc,bd)

# Clean Speech V2: independent acceptability gate, robust clean tails,
# and calibration-only tradeoffs. Research on reused development only.
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier
def clean_inputs(Z,N):
    q=Z[:,:,0]*Z[:,:,1]
    return np.c_[group_feat_v2(Z,N),q.max(1),q.mean(1),np.sort(q,axis=1)[:,-1]-np.sort(q,axis=1)[:,-2]]
def group_feat_v2(Z,N):
    return np.c_[Z[:,0,:9],Z[:,:,1],Z[:,0,rawstart+n+ix],N]
xf,xc,xd=clean_inputs(F,AF),clean_inputs(C,AC),clean_inputs(D,AD)
# Avoid selecting hard negatives from held development or calibration.
# Each difficulty estimate uses leave-one-fit-speaker-out at gate level;
# upstream OOF is not fully nested, so no independent risk guarantee.
oof=np.zeros(len(xf))
def gate(w=None):
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=8,min_samples_leaf=35,random_state=762)
for tr,va in LeaveOneGroupOut().split(xf,Ef,Sf):
    assert not set(Sf[tr])&set(Sf[va])
    m=gate().fit(xf[tr],Ef[tr])
    oof[va]=m.predict_proba(xf[va])[:,1]
assert np.isfinite(oof).all()
# Hard clean samples are the prior gate's most error-like *correct* sounds.
clean=~Ef
cut=float(np.quantile(oof[clean],.90))
hard=clean&(oof>=cut)
emit("CLEAN_V2_HARD_BANK",clean=int(clean.sum()),hard_clean=int(hard.sum()),speakers=len(set(Sf[hard])),cut=cut)
# Fit-only canonical-vs-alternative verifier, identical comparison reference.
cols=np.arange(rawstart,F.shape[2])
base=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=5,random_state=762)
base.fit(F[:,:,cols].reshape(-1,len(cols)),Yf.ravel(),sample_weight=np.full(Yf.size,.2))
def raw_predict(Z):
    return base.predict_proba(Z[:,:,cols].reshape(-1,len(cols)))[:,1].reshape(len(Z),5)
bc=.25*bc+.75*raw_predict(C);bd=.25*bd+.75*raw_predict(D)
report_matrix("v5_reference",bc,bd)

# Canonical competition: five candidate diagnoses plus accepted and
# missing-candidate classes. Missing candidate must not turn into a made-up edit.
import torch.nn.functional as nnf
from sklearn.metrics import average_precision_score
# Scaling is fit-only; calibration/development are never used for optimization.
x0=feat(F,AF,"raw");x1=feat(C,AC,"raw");x2=feat(D,AD,"raw")
mu=x0.reshape(-1,x0.shape[-1]).mean(0)
sig=np.maximum(x0.reshape(-1,x0.shape[-1]).std(0),1e-4)
def tensor(x):return torch.from_numpy(np.clip((x-mu)/sig,-10,10).astype("f"))
xf,xc,xd=map(tensor,(x0,x1,x2))
del x0,x1,x2
def labels(y,e):
    return torch.from_numpy(np.c_[y,~e,e&~y.any(1)].astype(bool))
tf,tc,td=labels(Yf,Ef),labels(Yc,Ec),labels(Yd,Ed)
assert tf.any(1).all() and tc.any(1).all() and td.any(1).all()
assert not (Yf&~Ef[:,None]).any()
class CanonicalCompetition(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(d,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,48),nn.GELU())
        self.attn=nn.MultiheadAttention(48,4,batch_first=True,dropout=.1)
        self.alt=nn.Sequential(nn.Linear(144,64),nn.GELU(),nn.Linear(64,1))
        self.none=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,x):
        h=self.enc(x)
        h=h+self.attn(h,h,h,need_weights=False)[0]
        pool=torch.cat([h.mean(1),h.max(1).values],1)
        alt=self.alt(torch.cat([h,pool[:,None,:].expand(-1,5,-1)],2)).squeeze(-1)
        return torch.cat([alt,self.none(pool)],1)
# Fit-only speaker weighting and hard-clean weighting selected by prior OOF gate.
sp_count=Counter(Sf)
sw=np.array([len(Sf)/(len(sp_count)*sp_count[s]) for s in Sf],dtype="f")
def fit_model(seed,hard_factor,margin):
    torch.manual_seed(seed);rg=np.random.default_rng(seed)
    net=CanonicalCompetition(xf.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.025)
    weights=torch.from_numpy(sw*np.where(Ef,4.,np.where(hard,hard_factor,1.)).astype("f"))
    for ep in range(22):
        net.train();ls=[]
        for ids in np.array_split(rg.permutation(len(xf)),math.ceil(len(xf)/96)):
            p=net(xf[ids]);gold=tf[ids]
            # Multi-gold groups use the marginal probability of any valid class.
            nll=torch.logsumexp(p,1)-torch.logsumexp(p.masked_fill(~gold,-1e9),1)
            loss=(nll*weights[ids]).mean()
            if margin:
                clean=gold[:,5];known=gold[:,:5].any(1)
                if clean.any():
                    z=p[clean,:5].max(1).values-p[clean,5]
                    top=z.topk(max(1,math.ceil(.2*len(z)))).values
                    loss=loss+margin*nnf.softplus(top+.5).mean()
                if known.any():
                    z=p[known,:5].masked_fill(~gold[known,:5],-1e9).max(1).values
                    loss=loss+margin*nnf.softplus(p[known,5]-z+.5).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            ls.append(float(loss.detach()))
        if ep%5==4 or ep==21:emit("COMPETITION_EPOCH",factor=hard_factor,margin=margin,epoch=ep+1,loss=float(np.mean(ls)))
    return net.eval()
def probabilities(net,x):
    with torch.inference_mode():
        p=torch.cat([net(x[i:i+256]).softmax(1) for i in range(0,len(x),256)]).numpy()
    assert p.shape==(len(x),7) and np.isfinite(p).all() and np.allclose(p.sum(1),1.,atol=1e-5)
    return p
emit("COMPETITION_SUPPORT",fit=len(tf),clean=int(tf[:,5].sum()),missing=int(tf[:,6].sum()),known=int(tf[:,:5].any(1).sum()),hard_clean=int(hard.sum()))
for factor,margin in ((1.,0.),(4.,0.),(4.,.5),(8.,1.)):
    net=fit_model(762,factor,margin)
    cp,dp=probabilities(net,xc),probabilities(net,xd)
    tag=f"competition_h{factor}_m{margin}"
    report_matrix(tag,cp[:,:5],dp[:,:5])
    report_matrix(tag+"_blend50",.5*cp[:,:5]+.5*bc,.5*dp[:,:5]+.5*bd)
    emit("COMPETITION_CLASSES",arm=tag,cal_missing_pred=int((cp.argmax(1)==6).sum()),dev_missing_pred=int((dp.argmax(1)==6).sum()),cal_clean_pred=int((cp.argmax(1)==5).sum()),dev_clean_pred=int((dp.argmax(1)==5).sum()))
    del net
emit("COMPETITION_TERMINAL",trained=4,new_scoring_comparisons=8,reference_comparisons=2,release_approved=False,scope="same frozen feature bank and reused development; 4 fit speakers; not fully nested upstream OOF; not a new acoustic encoder; no weights exported")
