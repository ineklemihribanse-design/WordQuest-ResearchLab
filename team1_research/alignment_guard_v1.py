"""Alignment uncertainty: exact CTC forward/backward plus occupancy features.
Independent implementation using in-repo tested posterior, not GOP-SF reproduction.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
import ctc_posterior_edits as base
from verifier_thresholds import select_threshold
from learner_boundary_experts import SPLIT
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
original=base.propose
def propose(lp,ref,ids,blank,post):
    cand=original(lp,ref,ids,blank,post)
    if cand is None:return None
    total,p=post;T=len(lp);N=len(ref);t=np.arange(T)
    # All path posterior, not an observed manual boundary.
    out=[]
    for j,alt,f in cand:
        g=j>=N;k=j-N if g else j;st=2*k if g else 2*k+1
        w=p[:,st];mass=w.sum();q=w/max(mass,1e-12);mu=float(q@t);sd=float(np.sqrt(q@((t-mu)**2)))
        entropy=-float(np.sum(q*np.log(q.clip(1e-12))))
        cum=q.cumsum();lo=int(np.searchsorted(cum,.05));hi=min(T-1,int(np.searchsorted(cum,.95)))
        left=p[:,st-1] if st else np.zeros(T);right=p[:,st+1] if st+1<p.shape[1] else np.zeros(T)
        overlap=float(np.sum(np.minimum(w,left+right))/max(mass,1e-12))
        a=blank if alt==39 else ids[alt];e=blank if g else ids[ref[k]]
        local=lp[lo:hi+1];delta=lp[:,a]-lp[:,e];valid=hi>=lo and len(local)>0
        features=[entropy,sd,max(0,hi-lo+1),overlap,float((q@delta)),float(np.sum(q*(delta>0))),float(np.exp(lp[:,blank])@q),float(np.mean(local[:,a]-local[:,e])) if valid else 0.,float(np.std(local[:,a]-local[:,e])) if valid else 0.,float(mass/T),float(total/T),float(f[0]/max(1.,mass)),float(f[0]/T)]
        z=np.r_[f,np.clip(features,-100,100)].astype("f");assert np.isfinite(z).all();out.append((j,alt,z))
    return out
def run(X,Y,G,A,groups):
    sp=np.array([r[0] for r in groups]);part=np.array([SPLIT[s] for s in sp]);f=np.flatnonzero(part[G]=="fit");c=np.flatnonzero(part=="cal");d=np.flatnonzero(part=="dev");other=np.flatnonzero(part[G]!="fit")
    gold=np.array([len(r[2]) for r in groups]);event=gold>0
    n=X.shape[1]-13;assert n==91
    methods=[("viterbi",np.r_[2,6,8,9,10:n]),("posterior",np.arange(1,n)),("full_ctc",np.arange(n)),("uncertainty",np.r_[np.arange(1,n),np.arange(n,n+11)]),("ctc_uncertainty_norm",np.arange(X.shape[1]))]
    for name,cols in methods:
        for kind in ("lr","hgb"):
            m=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=350)) if kind=="lr" else HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762)
            m.fit(X[f][:,cols],Y[f]);v=m.predict_proba(X[other][:,cols])[:,1];score,alt=base.select_scores(v,G[other],A[other],len(groups));score[score<0]=-np.inf
            # Counts one correctly identified phone per group; multi insertion remains in denominator.
            exact=np.array([a in r[2] for a,r in zip(alt,groups)])
            policies={}
            for tag,pr,rr,far,obj in (("strict",.95,.6,.002,"recall"),("stage1",.8,.15,.002,"recall"),("far002",0.,0.,.002,"recall"),("recall50",0.,.5,1.,"precision")):
                t=select_threshold(score[c],exact[c],event[c],gold[c],sp[c],pr,rr,far,objective=obj,wilson_min=.8 if tag=="strict" else 0.)
                policies[tag]=None if t is None else dict(threshold=t,cal=base.evaluate(score,alt,groups,c,t),dev=base.evaluate(score,alt,groups,d,t))
            emit("ALIGN_RESULT",arm=name+"_"+kind,policies=policies,release_approved=False)
    emit("ALIGN_TERMINAL",comparisons=10,release_approved=False,scope="CTC posterior uncertainty and length-normalized concrete hypotheses; not exact GOP-SF; same reused dev")
def selftest():
    base.self_test();rng=np.random.default_rng(762);v=rng.normal(size=(30,40));lp=v-np.logaddexp.reduce(v,axis=1)[:,None]
    ref=[0,1,2];ids={i:i for i in range(39)};p=base.posterior(lp,ref,39);r=propose(lp,ref,ids,39,p);assert r and all(len(f)==104 and np.isfinite(f).all() for _,_,f in r)
    emit("ALIGN_SELFTEST",passed=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");a=p.parse_args();torch.set_num_threads(2);selftest()
    if not a.selftest:
        base.propose=propose
        with tempfile.TemporaryDirectory(prefix="align-guard-") as w:run(*base.collect(Path(w),"hubert",False))
