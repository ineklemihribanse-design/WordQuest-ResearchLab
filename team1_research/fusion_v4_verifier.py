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
    g=gaps(rs);p=phones(rs);outputs=[]
    with torch.inference_mode():
        for st in range(0,len(ids),64):
            jj=np.asarray(ids[st:st+64]);x=batch_tensor(mat,jj)
            d,q,_=net(x,g[jj],p[jj]);ds=d.numpy();qq=q.numpy();prob=q.softmax(1).numpy()
            for i,j in enumerate(jj):
                k=int(qq[i].argmax());a=rs[j]["options"][k+1]
                alt=x[i,k+1].numpy();can=x[i,0].numpy()
                # Candidate scores, margins and acoustic evidence. No true label input.
                top=np.sort(qq[i])[-3:];pt=np.sort(prob[i])[-3:]
                z=np.r_[float(d[i].sigmoid()),pt[-1],ds[i],top[-1]-top[-2],top[-1]-top[-3],
                    float(-(prob[i]*np.log(prob[i].clip(1e-9,1))).sum()),float(g[j]),float(p[j]),float(k),alt,can,alt-can].astype("f")
                assert np.isfinite(z).all()
                outputs.append((a,float(d[i].sigmoid()),float(pt[-1]),z))
    assert len(outputs)==len(ids)
    return outputs
N=len(fit);oof=[None]*N
for fold,sp in enumerate(sorted(set(S))):
    tr=np.flatnonzero(S!=sp);va=np.flatnonzero(S==sp)
    assert not set(S[tr])&set(S[va])
    set_scale(X[grouped_rows(tr)])
    net,history=train_one(tr,762+fold)
    for j,r in zip(va,evidence(net,fit,X,va)):oof[j]=r
    emit("VERIFY_OOF_FOLD",fold=fold,fit=len(tr),held=len(va))
    del net
assert all(x is not None for x in oof)
# Original full-fit candidate generator, original training seed.
set_scale(X)
net,history=train_one(np.arange(N),762)
del X
cal,cx=load_part("calibration");cp=evidence(net,cal,cx,np.arange(len(cal)));del cx
dev,dx=load_part("development");dp=evidence(net,dev,dx,np.arange(len(dev)));del dx,net
assert not(set(S)&{r["sp"] for r in cal}) and not(set(S)&{r["sp"] for r in dev})
assert not({r["sp"] for r in cal}&{r["sp"] for r in dev})
def unpack(rs,p):
    g=[set(r["gold"]) for r in rs]
    return (np.stack([a[3] for a in p]),np.array([a[0] in b for a,b in zip(p,g)]),
        np.array([bool(b) for b in g]),np.array([len(b) for b in g]),np.array([r["sp"] for r in rs]))
F,Yf,Ef,Gf,Sf=unpack(fit,oof);C,Yc,Ec,Gc,Sc=unpack(cal,cp);D,Yd,Ed,Gd,Sd=unpack(dev,dp)
assert set(Yf)=={False,True} and np.all(Yf<=Ef)
def scores(p):return np.array([q*r for _,q,r,_ in p])
bf,bc,bd=map(scores,(oof,cp,dp))
def measure(s,y,e,g,sp,t):
    alert=np.isfinite(s)&(s>=t);tp=int((alert&y).sum());n=int(alert.sum());fp=n-tp
    return dict(tp=tp,fp=fp,alerts=n,gold=int(g.sum()),precision=tp/n if n else None,recall=tp/max(1,int(g.sum())),
        detection_recall=int((alert&e).sum())/max(1,int(e.sum())),clean_far=int((alert&~e).sum())/max(1,int((~e).sum())),
        true_speakers=len(set(sp[alert&y])),wrong_alternative=int((alert&e&~y).sum()),false_clean=int((alert&~e).sum()))
def threshold(s,precision,recall,far):
    finite=np.flatnonzero(np.isfinite(s))
    if not len(finite):return None
    ix=finite[np.argsort(-s[finite],kind="stable")];ends=np.r_[np.flatnonzero(np.diff(s[ix])!=0),len(ix)-1]
    tp=np.cumsum(Yc[ix])[ends];n=ends+1;prec=tp/n;f=np.cumsum(~Ec[ix])[ends]/max(1,(~Ec).sum());r=tp/max(1,Gc.sum())
    eligible=np.flatnonzero((prec>=precision)&(r>=recall)&(f<=far)&(n>=20))
    for j in sorted(eligible,key=lambda j:(-tp[j],-prec[j],n[j])):
        t=float(s[ix[ends[j]]]);m=measure(s,Yc,Ec,Gc,Sc,t)
        if m["true_speakers"]>=3:return t
    return None
def report(name,cs,ds,**extra):
    assert len(cs)==len(cal) and len(ds)==len(dev)
    res={}
    for title,pr,rr,far in [("stage1",.60,.65,.05),("stage2",.80,.65,.02),("stage3",.90,.60,.005),("strict",.95,.60,.002),("far002_frontier",0.,0.,.002),("far005_frontier",0.,0.,.005),("recall50",0.,.5,1.),("recall65",0.,.65,1.)]:
        t=threshold(cs,pr,rr,far)
        res[title]=None if t is None else dict(threshold=t,cal=measure(cs,Yc,Ec,Gc,Sc,t),dev=measure(ds,Yd,Ed,Gd,Sd,t))
    emit("VERIFY_RESULT",arm=name,ap=float(average_precision_score(Yd,ds)),policies=res,release_approved=False,**extra)
def select_cols(family):
    n=len(names);out=list(range(9))
    if family=="scores":return np.array(out)
    for j,k in enumerate(names):
        match=(family=="all" or
            family=="raw" and ("raw_" in k or "logprob" in k or "temporal" in k or k.endswith("_ctc_delta")) or
            family=="physical" and k.startswith("phys") or
            family=="aux" and k.startswith(("can_","err","attr","boundary","lora_")) or
            family=="posterior" and k.endswith(("_mass","_exp","_alt","_blank","_available")) or
            family=="context" and k.split("=",1)[0] in base)
        if match:out.extend([9+j,9+n+j,9+2*n+j])
    return np.array(out)
def make(kind):
    if kind=="lr":return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400))
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=5,random_state=762)
def fit_model(kind,col,ix,w):
    m=make(kind);x=F[ix][:,col];y=Yf[ix]
    if kind=="lr":m.fit(x,y,logisticregression__sample_weight=w)
    else:m.fit(x,y,sample_weight=w)
    return m
def predict_model(m,col,x):return m.predict_proba(x[:,col])[:,1]
# False alerts consist of correct utterances AND wrong alternatives on real errors.
emit("VERIFY_BANK",fit=len(fit),cal=len(cal),dev=len(dev),fit_speakers=len(set(Sf)),oof_exact=int(Yf.sum()),
    oof_errors=int(Gf.sum()),oof_clean_false_at_point2=int(((bf>=.2)&~Ef).sum()),oof_wrong_alt_at_point2=int(((bf>=.2)&Ef&~Yf).sum()),features=len(names),
    source_run=48244088733,release_approved=False)
report("fusion_v3_reproduced_product",bc,bd)
report("fusion_v3_reproduced_detector",C[:,0],D[:,0])
idx=np.arange(len(F));hard=(bf>=.2)&~Yf;wrong=Ef&~Yf
specs=[
 ("score_lr","lr","scores","plain"),("score_hgb","hgb","scores","plain"),
 ("all_lr","lr","all","plain"),("all_hgb","hgb","all","plain"),
 ("hard_negative_lr","lr","all","hard"),("hard_negative_hgb","hgb","all","hard"),
 ("wrong_alternative_hgb","hgb","all","wrong"),("speaker_balanced_hgb","hgb","all","speaker"),
 ("raw_logit_evidence","hgb","raw","hard"),("posterior_evidence","hgb","posterior","hard"),
 ("physical_evidence","hgb","physical","hard"),("auxiliary_evidence","hgb","aux","hard"),
 ("context_evidence","hgb","context","hard"),("iterative_hard_negative","hgb","all","iterative"),
 ("candidate_retention_weighted","hgb","all","retain"),("clean_far_weighted","hgb","all","far")]
for name,kind,family,mode in specs:
    col=select_cols(family);w=np.ones(len(F))
    if mode in ("hard","iterative"):w[hard]=4.
    if mode=="wrong":w[wrong]=5.
    if mode=="speaker":
        cnt=Counter(Sf);w=np.array([len(Sf)/(len(cnt)*cnt[s]) for s in Sf])
    if mode=="retain":w[Yf&(bf>=.2)]=4.
    if mode=="far":w[~Ef]=4.;w[Yf]=2.
    if mode=="iterative":
        # Second-level out-of-speaker predictions; base features already OOF,
        # not a fully nested independent meta validation. Only fit rows used.
        second=np.zeros(len(F))
        for sp in sorted(set(Sf)):
            tr=np.flatnonzero(Sf!=sp);va=np.flatnonzero(Sf==sp)
            m=fit_model(kind,col,tr,w[tr]);second[va]=predict_model(m,col,F[va])
        w[(second>=.5)&~Yf]*=3.
    m=fit_model(kind,col,idx,w);cs=predict_model(m,col,C);ds=predict_model(m,col,D)
    report(name,cs,ds,features=len(col),fit_only_weighting=mode)
    if name=="all_hgb":all_cs,all_ds=cs,ds
# Five extra controlled decision policies on same verifier, no dev threshold tuning.
for weight in (.25,.5,.75):
    report("candidate_verifier_blend_"+str(weight),weight*bc+(1-weight)*all_cs,weight*bd+(1-weight)*all_ds)
# Specialized edit-type and phone-family validators, fallback to shared model.
for mode in ("edit_type","phone"):
    col=select_cols("all");cs=all_cs.copy();ds=all_ds.copy()
    fc=F[:,6].astype(int) if mode=="edit_type" else F[:,7].astype(int)
    cc=C[:,6].astype(int) if mode=="edit_type" else C[:,7].astype(int)
    dc=D[:,6].astype(int) if mode=="edit_type" else D[:,7].astype(int)
    supported=0
    for k in np.unique(fc):
        tr=np.flatnonzero(fc==k)
        if Yf[tr].sum()<20 or (~Yf[tr]).sum()<40 or len(set(Sf[tr][Yf[tr]]))<3:continue
        m=fit_model("hgb",col,tr,np.where(hard[tr],4.,1.))
        if np.any(cc==k):cs[cc==k]=predict_model(m,col,C[cc==k])
        if np.any(dc==k):ds[dc==k]=predict_model(m,col,D[dc==k])
        supported+=1
    report("specialized_"+mode,cs,ds,supported_groups=supported)
emit("VERIFY_TERMINAL",comparisons=23,release_approved=False,scope="four fit speakers, reused development, not independent learner test")
