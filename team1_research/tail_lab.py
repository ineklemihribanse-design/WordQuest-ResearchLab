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
from scipy.stats import binom
from torch.nn import functional as NF
import gc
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
    emit("TAIL_OOF_FOLD",fold=fold,fit=len(tr),held=len(va))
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
del oof,cp,dp;gc.collect()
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
    emit("TAIL_RESULT",arm=name,ap=float(average_precision_score(dy,ds)),chosen_exact_ceiling=float(dy.sum()/Gd.sum()),policies=res,release_approved=False)
def ceiling(y,g):
    return {str(k):float(y[:,:k].any(1).sum()/g.sum()) for k in (1,2,3,5)}
emit("TAIL_CEILING",fit=ceiling(Yf,Gf),cal=ceiling(Yc,Gc),dev=ceiling(Yd,Gd),fit_speakers=len(set(Sf)),source_run=48244088733)
# Global clean-location maximum tails; not a tiny minibatch quantile.
n=len(names);raw=np.r_[np.arange(9),np.arange(9+3*n,F.shape[2])]
sc=StandardScaler()
for st in range(0,len(F),512):sc.partial_fit(F[st:st+512,:,raw].reshape(-1,len(raw)))
mu=sc.mean_.astype("f");sd=sc.scale_.astype("f").clip(1e-5)
def convert(z):return torch.from_numpy(np.clip((z[:,:,raw]-mu)/sd,-12,12).astype("f"))
Xf,Xc,Xd=map(convert,(F,C,D));Yt=torch.from_numpy(Yf)
positive=np.flatnonzero(Yf.any(1));clean=np.flatnonzero(~Ef)
assert len(positive)>100 and len(clean)>1000 and (Yf.sum(1)<=1).all()
class TailNet(nn.Module):
    def __init__(self,n):
        super().__init__();self.enc=nn.Sequential(nn.Linear(n,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,48),nn.GELU());self.head=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x):
        h=self.enc(x);return self.head(torch.cat([h,h.mean(1,keepdim=True).expand_as(h)],-1)).squeeze(-1)
def predict(net,X):
    net.eval()
    with torch.inference_mode():return torch.cat([net(x) for x in X.split(256)]).numpy()
def np_cut(scores,alpha,delta):
    s=np.sort(np.asarray(scores,dtype=np.float64));n=len(s);k=np.arange(1,n+1)
    ok=np.flatnonzero(binom.sf(k-1,n,1-alpha)<=delta)
    return None if not len(ok) else float(np.nextafter(s[ok[0]],np.inf))
def final_report(name,cs,ds):
    ck=cs.argmax(1);dk=ds.argmax(1);u=cs[np.arange(len(C)),ck].astype("d");v=ds[np.arange(len(D)),dk].astype("d")
    report(name,u,v,ck,dk)
    cy=Yc[np.arange(len(C)),ck];dy=Yd[np.arange(len(D)),dk];res={}
    for alpha in (.01,.005,.002):
        t=np_cut(u[~Ec],alpha,.05/24)
        res[str(alpha)]=None if t is None else dict(threshold=t,cal=measure(u,cy,Ec,Gc,Sc,t),dev=measure(v,dy,Ed,Gd,Sd,t),max_cal_speaker_far=max(float(((u>=t)&~Ec&(Sc==s)).sum()/max(1,(~Ec&(Sc==s)).sum())) for s in set(Sc)),iid_location_proxy_only=True,speaker_certified=False)
    emit("TAIL_NP",arm=name,policies=res,release_approved=False)
col=np.arange(9+3*n+2,F.shape[2])
m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=5,random_state=762).fit(F[:,:,col].reshape(-1,len(col)),Yf.ravel(),sample_weight=np.full(Yf.size,.2))
cs=m.predict_proba(C[:,:,col].reshape(-1,len(col)))[:,1].reshape(len(C),5);ds=m.predict_proba(D[:,:,col].reshape(-1,len(col)))[:,1].reshape(len(D),5)
final_report("v5_raw_control",.25*C[:,:,0]*C[:,:,1]+.75*cs,.25*D[:,:,0]*D[:,:,1]+.75*ds)
del m,cs,ds
def run(name,alpha,mode):
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=TailNet(Xf.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    speakers=np.unique(Sf);sw=np.ones(len(speakers))/len(speakers);groups=np.searchsorted(speakers,Sf)
    for ep in range(16):
        old=predict(net,Xf);neg=old[clean].max(1);k=max(1,int(np.ceil(alpha*len(clean))))
        tail=clean[np.argsort(-neg,kind="stable")[:k]]
        good=old[positive,Yf[positive].argmax(1)]
        lower=positive[np.argsort(good,kind="stable")[:max(1,int(.5*len(positive)))]]
        if mode=="dro":
            costs=np.array([np.mean(np.logaddexp(0,old[(Sf==s)&~Ef].max(1))) for s in speakers]);sw*=np.exp(.5*(costs-costs.max()));sw/=sw.sum()
        order=rng.permutation(len(F));net.train();losses=[]
        for st in range(0,len(order),128):
            ix=order[st:st+128];hi=rng.choice(tail,min(32,len(tail)),replace=False)
            pool=lower if mode=="two_way" else positive;pi=rng.choice(pool,32,replace=len(pool)<32)
            q=net(Xf[ix]);y=Yt[ix].float();weights=torch.where(y>0,5.,1.)
            if mode=="dro":weights=weights*torch.from_numpy((sw[groups[ix]]*len(speakers)).astype("f"))[:,None]
            loss=(NF.binary_cross_entropy_with_logits(q,y,reduction="none")*weights).mean()
            qn=net(Xf[hi]).max(1).values;r=net(Xf[pi]);mask=Yt[pi];qp=r.gather(1,mask.long().argmax(1)[:,None]).flatten()
            if mode=="cvar":loss=loss+NF.softplus(qn).mean()+.6*NF.softplus(-qp).mean()
            else:loss=loss+.8*NF.softplus(qn[None,:]-qp[:,None]+.4).mean()
            wrong=r.masked_fill(mask,-1e4).max(1).values;loss=loss+.4*NF.softplus(wrong-qp+.3).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();losses.append(float(loss.detach()))
        if ep in (0,3,7,15):emit("TAIL_EPOCH",arm=name,epoch=ep+1,global_clean_tail=k,loss=float(np.mean(losses)))
    final_report(name,1/(1+np.exp(-np.clip(predict(net,Xc),-40,40))),1/(1+np.exp(-np.clip(predict(net,Xd),-40,40))))
for alpha in (.05,.01,.005,.002):run("pauc_"+str(alpha),alpha,"pauc")
run("cvar_002",.002,"cvar")
run("speaker_dro_005",.005,"dro")
run("two_way_pauc_002",.002,"two_way")
emit("TAIL_TERMINAL",trained=7,controls=1,np_policy_count=3,scope="four fit speakers; empirical tail surrogates; NP iid proxy not speaker guarantee; reused development",release_approved=False)
