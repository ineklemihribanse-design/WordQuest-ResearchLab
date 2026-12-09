"""DecisionLab v1: controlled B score audit on the existing full learner cohort.
Reproduce the rival network, freeze it, compare decision rules on identical
examples. Fit-only speaker cross-fitting for learned exact-alert probability.
No per-record evidence or weights exported. L2-ARCTIC CC BY-NC research only.
"""
import argparse,json,collections
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import expit,softmax,logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from b_subregion_rival import collect,Net,ATTR
from learner_boundary_experts import PHONES,IDX

DIRECTIONS=[("AE","EH"),("EH","AE"),("D","T"),("T","D")]
def fit(X,E,Y,f,epochs=12):
    imp=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True).fit(X[f])
    sc=StandardScaler().fit(imp.transform(X[f]))
    Z=sc.transform(imp.transform(X)).clip(-10,10).astype("f")
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Net(Z.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    attr=torch.tensor(ATTR,dtype=torch.float32)
    for ep in range(epochs):
        net.train();losses=[]
        for st in np.array_split(rng.permutation(f),int(np.ceil(len(f)/256))):
            e=torch.from_numpy(E[st]).long();y=torch.from_numpy(Y[st]).long()
            q,h,det,a,v=net(torch.from_numpy(Z[st]),e);err=(e!=y).float()
            w=torch.where(err>0,2.,1.+2*det.detach().sigmoid()**2)
            loss=F.cross_entropy(h,y)+.4*F.cross_entropy(q,y)+(w*F.binary_cross_entropy_with_logits(det,err,reduction="none")).mean()
            loss=loss+.35*F.binary_cross_entropy_with_logits(a,attr[y])
            er=e!=y;idx=torch.arange(len(e))
            if er.any():loss=loss+.4*F.relu(1.+h[idx,e]-h[idx,y])[er].mean()
            if (~er).any():
                alt=h.clone();alt[idx,e]=-100
                loss=loss+.3*F.relu(.7+alt.max(1).values-h[idx,e])[~er].mean()
            sim=v@v.T;pos=(y[:,None]==y[None,:])&~torch.eye(len(y),dtype=torch.bool)
            neg=(e[:,None]==e[None,:])&(y[:,None]!=y[None,:])
            if pos.any():loss=loss+.1*(1-sim[pos]).mean()
            if neg.any():loss=loss+.15*F.relu(sim[neg]-.2).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            losses.append(float(loss.detach()))
        print("DECISION_BASE_EPOCH",json.dumps(dict(epoch=ep+1,fit_positions=len(f),loss=float(np.mean(losses)))),flush=True)
    return net,Z

def evidence(net,Z,E,ix):
    net.eval();out=[]
    with torch.inference_mode():
        for start in range(0,len(ix),1024):
            ids=ix[start:start+1024];e=torch.from_numpy(E[ids]).long()
            q,h,d,_,_=net(torch.from_numpy(Z[ids]),e)
            out.append(np.c_[h.numpy(),q.numpy(),d.numpy()])
    return np.concatenate(out)

def scores(raw,E):
    h=raw[:,:39].astype("d");q=raw[:,39:78].astype("d");det=raw[:,78]
    i=np.arange(len(E));p=softmax(h,axis=1);pc=p[i,E]
    masked=h.copy();masked[i,E]=-np.inf
    alt=masked.argmax(1);av=h[i,alt];pv=p[i,alt]
    masked[i,alt]=-np.inf
    second=masked.max(1)
    d=expit(det);mass=1-pc;cond=np.exp(av-logsumexp(np.where(np.eye(39,dtype=bool)[E],-np.inf,h),axis=1))
    margin=av-h[i,E];rival=av-second;identity=q[i,alt]-q[i,E]
    arms={"product":pv*d,"alt_probability":pv,"error_head":d,"noncanonical_mass":mass,
          "conditional_product":cond*d,"logit_margin":expit(margin),
          "identity_margin":expit(identity),"alternative_separation":expit(rival)}
    # All features at inference derive from acoustic evidence and expected target.
    Z=np.c_[pc,pv,d,mass,cond,margin,rival,identity,logsumexp(h,axis=1)-h[i,E],np.eye(39)[E],np.eye(39)[alt]]
    return alt,arms,Z,h.argmax(1),pv,d

def stats(score,exact,event,clean,sp,t):
    a=np.isfinite(score)&(score>=t);tp=int((a&exact).sum());fp=int(a.sum())-tp
    return dict(tp=tp,fp=fp,fn=int(event.sum())-tp,alerts=int(a.sum()),
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/max(1,event.sum()),
        clean_far=float((a&clean).sum()/max(1,clean.sum())),
        other_error_fp=int((a&~clean&~exact).sum()),true_speakers=len(set(sp[a&exact])))
def wilson(tp,n):
    if not n:return 0.
    p=tp/n;z=1.96
    return (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
def choose(score,exact,event,clean,sp,goal=.95,far=.002,min_alerts=20):
    # Exact sorted threshold sweep, ties grouped. Only calibration is searched.
    finite=np.flatnonzero(np.isfinite(score))
    if not len(finite):return None,None
    ix=finite[np.argsort(-score[finite],kind="stable")]
    end=np.r_[np.flatnonzero(np.diff(score[ix])!=0),len(ix)-1]
    tp=np.cumsum(exact[ix])[end];fp=np.cumsum(clean[ix])[end];n=end+1
    p=tp/n;f=fp/max(1,clean.sum())
    lo=np.array([wilson(int(a),int(b)) for a,b in zip(tp,n)])
    eligible=np.flatnonzero((p>=goal)&(f<=far)&(n>=min_alerts)&(lo>=.8))
    gate=None
    for j in sorted(eligible,key=lambda j:(-tp[j],-p[j],n[j])):
        t=float(score[ix[end[j]]]);m=stats(score,exact,event,clean,sp,t)
        if m["true_speakers"]>=3:gate=(t,m);break
    front=None
    ix2=np.flatnonzero((f<=far)&(tp>0))
    if len(ix2):
        j=max(ix2,key=lambda j:(tp[j],p[j],-n[j]))
        t=float(score[ix[end[j]]]);front=(t,stats(score,exact,event,clean,sp,t))
    return gate,front
def cluster_ci(score,exact,event,clean,S,t,n=1000):
    groups=[np.flatnonzero(S==s) for s in np.unique(S)]
    rng=np.random.default_rng(762);vals=[]
    for _ in range(n):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        m=stats(score[ix],exact[ix],event[ix],clean[ix],S[ix],t)
        vals.append([m["precision"] if m["precision"] is not None else np.nan,m["recall"],m["clean_far"]])
    a=np.array(vals);out={}
    for j,k in enumerate(("precision","recall","clean_far")):
        x=a[:,j];x=x[np.isfinite(x)]
        out[k]=np.quantile(x,[.025,.975]).tolist() if len(x) else None
    out["undefined_precision_bootstraps"]=int(np.isnan(a[:,0]).sum())
    out["speakers"]=len(groups)
    return out

def report(name,score,alt,E,Y,S,c,d,scope="all",direction=None):
    event=(Y!=E);clean=(Y==E);exact=event&(alt==Y)
    if direction is not None:
        k,j=direction
        c=c[E[c]==k];d=d[E[d]==k]
        event=(Y==j)&(E==k);exact=event&(alt==j)
        score=np.where(alt==j,score,-np.inf)
    assert len(c) and len(d)
    gate,front=choose(score[c],exact[c],event[c],clean[c],S[c])
    # Same .2% calibration FAR frontier; dev is not searched.
    r=stats(score[d],exact[d],event[d],clean[d],S[d],gate[0] if gate else np.inf)
    exploratory=stats(score[d],exact[d],event[d],clean[d],S[d],front[0]) if front else None
    ranking=score[d].copy();ranking[~np.isfinite(ranking)]=-1.
    print("DECISION_RESULT",json.dumps(dict(arm=name,scope=scope,direction=[PHONES[x] for x in direction] if direction else None,
        cal_events=int(event[c].sum()),dev_events=int(event[d].sum()),dev_clean=int(clean[d].sum()),
        cal_speakers=len(set(S[c])),dev_speakers=len(set(S[d])),
        gate=gate[1] if gate else None,threshold=gate[0] if gate else None,dev=r,
        frontier_cal=front[1] if front else None,frontier_dev=exploratory,
        frontier_ci=cluster_ci(score[d],exact[d],event[d],clean[d],S[d],front[0]) if front else None,
        exact_AP=float(average_precision_score(exact[d],ranking)) if exact[d].any() else None,
        event_AP=float(average_precision_score(event[d],ranking)) if event[d].any() else None,
        release_approved=False)),flush=True)
    return front

def selftest():
    raw=np.zeros((2,79));raw[:,0]=4;raw[:,1]=3;raw[:,78]=1
    alt,arms,z,full,p,d=scores(raw,np.array([0,0]))
    assert alt.tolist()==[1,1] and full.tolist()==[0,0]
    assert np.allclose(arms["product"],p*d) and np.all(arms["conditional_product"]>=arms["product"])
    assert np.all(arms["logit_margin"]<.5)
    s=np.array([.8,.8,.4,.2]);e=np.array([True,False,True,False]);clean=~e;sp=np.array(["a","b","c","d"])
    g,f=choose(s,e,e,clean,sp,far=0.);assert g is None and f is None
    g,f=choose(s,e,e,clean,sp,far=.5);assert f[1]["tp"]==2 and f[1]["fp"]==1
    print("DECISION_SELFTEST_OK",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--epochs",type=int,default=12);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);selftest()
    z,parts=collect(a.work);X,E,Y,S=[z[k] for k in ("X","E","Y","S")];f,c,d=parts
    assert not(set(S[f])&set(S[c])) and not(set(S[f])&set(S[d])) and not(set(S[c])&set(S[d]))
    raw=np.zeros((len(E),79),dtype="f");coverage=np.zeros(len(E),int)
    for tr,va in GroupKFold(3).split(f,groups=S[f]):
        net,Z=fit(X,E,Y,f[tr],a.epochs);raw[f[va]]=evidence(net,Z,E,f[va]);coverage[f[va]]+=1;del net,Z
    assert np.all(coverage[f]==1)
    net,Z=fit(X,E,Y,f,a.epochs);raw[np.r_[c,d]]=evidence(net,Z,E,np.r_[c,d]);del net,Z
    alt,arms,Z,full,pv,det=scores(raw,E);exact=(Y!=E)&(alt==Y)
    calibrator=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
    calibrator.fit(Z[f],exact[f]);arms["learned_exact"]=calibrator.predict_proba(Z)[:,1]
    global_front={}
    for name,score in arms.items():
        global_front[name]=report(name,score,alt,E,Y,S,c,d)
        for k,j in DIRECTIONS:report(name,score,alt,E,Y,S,c,d,"direction_specific",(IDX[k],IDX[j]))
    t=global_front["product"][0] if global_front["product"] else np.inf
    for k,j in DIRECTIONS:
        e,y=IDX[k],IDX[j];ids=d[(E[d]==e)&(Y[d]==y)]
        m=collections.Counter()
        for i in ids:
            if alt[i]!=y:m["wrong_alternative"]+=1
            elif arms["product"][i]>=t:m["alert_at_global_frontier"]+=1
            elif full[i]==e:m["expected_beats_alternative"]+=1
            elif pv[i]<t and det[i]<t:m["both_components_below_product_cutoff"]+=1
            elif pv[i]<t:m["alternative_component_below_product_cutoff"]+=1
            elif det[i]<t:m["detector_component_below_product_cutoff"]+=1
            else:m["product_only_below_cutoff"]+=1
        assert sum(m.values())==len(ids)
        def quant(x):return np.quantile(x,[.1,.5,.9]).tolist() if len(x) else None
        print("DECISION_LOSS",json.dumps(dict(expected=k,observed=j,events=len(ids),rank_correct=int((alt[ids]==y).sum()),full_rank_correct=int((full[ids]==y).sum()),global_product_frontier_threshold=t if np.isfinite(t) else None,exclusive_counts=m,component_quantiles=dict(alt=quant(pv[ids]),detector=quant(det[ids]),product=quant(arms["product"][ids])),note="diagnostic partition; component cutoffs not calibrated independently")),flush=True)
    print("DECISION_COMPLETE",json.dumps(dict(arms=len(arms),directions=len(DIRECTIONS),scope="reused development only; no independent deployment approval")),flush=True)
if __name__=="__main__":main()
