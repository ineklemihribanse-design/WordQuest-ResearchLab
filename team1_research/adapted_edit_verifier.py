"""Calibrated three-edit candidate verifier on adapted CTC.
Acoustic training speakers and verifier training speakers disjoint.
Full sequence likelihood and acoustic posterior evidence. No gold features,
no test thresholds, one exact event per group, multi-insert counted as misses.
"""
import collections,json,math,time
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from verifier_thresholds import select_threshold
import ctc_posterior_edits as edit
from sequence_multitask_ctc import greedy,consensus
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def bank(net,parts,dev,deadline):
    # Reuse trained CTC with all 39 normalized phone IDs; blank zero.
    ids={i:i+1 for i in range(39)}
    def likelihood(lp,refs,blank):
        ans=[];T=len(lp)
        for st in range(0,len(refs),48):
            seq=refs[st:st+48];ls=torch.tensor([len(x) for x in seq],dtype=torch.long)
            y=torch.tensor([v for x in seq for v in x],dtype=torch.long,device=dev)
            x=torch.from_numpy(lp.astype("f")).to(dev)[:,None,:].expand(T,len(seq),40).contiguous()
            q=-torch.nn.functional.ctc_loss(x,y,torch.full((len(seq),),T,dtype=torch.long),ls,blank=blank,reduction="none",zero_infinity=False)
            ans.extend(q.cpu().numpy().tolist())
        return ans
    edit.seq_likelihood=likelihood
    X=[];Y=[];G=[];A=[];groups=[];raw=[];audit=collections.Counter()
    net.eval()
    with torch.inference_mode():
        for part,rows in parts.items():
            for ix,r in enumerate(rows):
                if time.monotonic()>deadline:raise TimeoutError("candidate extraction budget")
                _,o=net(torch.from_numpy(r[2]).to(dev));lp=o.float().log_softmax(-1).cpu().numpy().astype("d")
                ref=[v-1 for v in r[3]];slots=[[] if e==y else [39 if y==0 else y-1] for e,y in zip(r[3],r[6])]
                gaps=[[y-1 for y in g] for g in r[7]]
                pred,pg,_=consensus(r[3],greedy(o.cpu()))
                base=[-1 if y is None or y==e else 39 if y==0 else y-1 for e,y in zip(r[3],pred)]
                base += [g[0]-1 if g is not None and len(g)==1 else -1 for g in pg]
                offset=len(groups)
                for j,g in enumerate(slots+gaps):
                    groups.append((part,r[1],j>=len(ref),g));raw.append(base[j])
                p=edit.posterior(lp,r[3],0)
                if p is None:audit["posterior_failed"]+=1;continue
                cand=edit.propose(lp,ref,ids,0,p)
                if cand is None:audit["viterbi_failed"]+=1;continue
                for j,k,f in cand:
                    X.append(f);Y.append(k in groups[offset+j][3]);G.append(offset+j);A.append(k)
                audit["clips"]+=1
                if ix%100==0:emit("DIRECT_FEATURES",part=part,clips=ix,groups=len(groups),candidates=len(X))
    assert X and len(raw)==len(groups)
    return np.stack(X),np.asarray(Y),np.asarray(G),np.asarray(A),groups,np.asarray(raw),dict(audit)
def run(net,parts,dev,deadline,name):
    X,Y,G,A,groups,raw,audit=bank(net,parts,dev,deadline)
    P=np.array([r[0] for r in groups]);S=np.array([r[1] for r in groups]);gap=np.array([r[2] for r in groups]);gold=[r[3] for r in groups]
    count=np.array([len(g) for g in gold]);event=count>0;gd=np.array([g==[39] for g in gold])
    support={k:dict(groups=int((P==k).sum()),sub=int(count[(P==k)&~gap&~gd].sum()),deletion=int(count[(P==k)&gd].sum()),insertion=int(count[(P==k)&gap].sum())) for k in ("verifier","cal","dev")}
    emit("DIRECT_SUPPORT",arm=name,support=support,audit=audit)
    f=np.flatnonzero(P[G]=="verifier");other=np.flatnonzero(P[G]!="verifier")
    assert Y[f].sum()>=20 and (~Y[f]).sum()>=100
    c=np.flatnonzero(P=="cal");d=np.flatnonzero(P=="dev")
    ceiling={k:{} for k in support}
    covered=np.zeros(len(groups),bool);covered[G[Y]]=True
    for k in support:
        for typ,mask in (("sub",~gap&~gd),("del",gd),("ins",gap)):
            ix=(P==k)&mask;ceiling[k][typ]=float(covered[ix].sum()/max(1,count[ix].sum()))
    def assess(score,pred,part,t,kind,true_cache=None):
        goldmask=np.ones(len(groups),bool) if kind=="all" else gap if kind=="ins" else (~gap&gd) if kind=="del" else (~gap&~gd)
        relevant=np.ones(len(groups),bool) if kind=="all" else gap if kind=="ins" else ~gap
        allowed=np.ones(len(groups),bool) if kind=="all" else gap if kind=="ins" else (~gap&(pred==39)) if kind=="del" else (~gap&(pred!=39))
        a=np.isfinite(score)&(score>=t)&(pred>=0)&allowed
        true=(np.array([p in g for p,g in zip(pred,gold)]) if true_cache is None else true_cache)&goldmask
        tps=int((a[part]&true[part]).sum());n=int(a[part].sum());den=int(count[part][goldmask[part]].sum())
        clean=(~event)&relevant;cf=int((a[part]&clean[part]).sum())
        return dict(tp=tps,fp=n-tps,fn=den-tps,precision=tps/n if n else None,recall=tps/max(1,den),clean_far=cf/max(1,int(clean[part].sum())),negative_far=float((a[part]&~true[part]).sum()/max(1,int((~event[part]&relevant[part]).sum()))),true_speakers=len(set(S[part][a[part]&true[part]])))
    def report(arm,score,pred):
        out={};true_cache=np.array([p in g for p,g in zip(pred,gold)])
        for kind in ("all","sub","del","ins"):
            # Cal-only grid. Other event types remain false diagnoses, not clean.
            cand=score[c][np.isfinite(score[c])];ts=np.unique(np.r_[np.linspace(0,1,101),np.quantile(cand,np.linspace(.5,1,101))]) if len(cand) else []
            trials=[(float(t),assess(score,pred,c,t,kind,true_cache)) for t in ts]
            policies={}
            for key,prec,rec,far in (("strict",.95,.6,.002),("stage1",.8,.15,.002),("far002",0.,0.,.002),("recall50",0.,.5,1.)):
                ok=[(t,m) for t,m in trials if m["tp"]+m["fp"]>=20 and m["true_speakers"]>=3 and m["precision"] is not None and m["precision"]>=prec and m["recall"]>=rec and m["clean_far"]<=far]
                if key=="strict":
                    def lower(m):
                        n=m["tp"]+m["fp"];p=m["precision"];z=1.96
                        return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
                    ok=[(t,m) for t,m in ok if lower(m)>=.8]
                if ok:
                    t,m=max(ok,key=lambda z:(z[1]["precision"],z[1]["recall"]) if key=="recall50" else (z[1]["recall"],z[1]["precision"]))
                    policies[key]=dict(threshold=t,cal=m,dev=assess(score,pred,d,t,kind,true_cache))
                else:policies[key]=None
            out[kind]=policies
        return dict(arm=arm,policies=out)
    results=[]
    # Raw greedy baseline kept separate, including unsupported hypotheses.
    rawscore=np.where(raw>=0,1.,-np.inf)
    baseline={k:assess(rawscore,raw,d,.5,k) for k in ("all","sub","del","ins")}
    for tag,cols,kind in [("local_only",np.arange(1,X.shape[1]),"hgb"),("full_ctc_lr",np.arange(X.shape[1]),"lr"),("full_ctc_hgb",np.arange(X.shape[1]),"hgb")]:
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=300)) if kind=="lr" else HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=762)
        m.fit(X[f][:,cols],Y[f]);prob=m.predict_proba(X[other][:,cols])[:,1]
        score,pred=edit.select_scores(prob,G[other],A[other],len(groups));score[score<0]=-np.inf
        results.append(report(tag,score,pred))
    return dict(support=support,candidate_ceiling=ceiling,raw_greedy=baseline,comparisons=results,release_approved=False,scope="same reused L2 cohort, one candidate per gap; multiple insertions count in denominator")
