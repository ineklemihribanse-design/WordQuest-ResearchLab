"""DecisionLab follow-through: shared all-39 scoring and simultaneous speaker risk.
No final-test claim. L2-ARCTIC NC research; aggregate-only output.
"""
import argparse,json,collections
from pathlib import Path
import numpy as np
import torch
from scipy.stats import beta
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from b_subregion_rival import collect
from decisionlab_score_audit import fit,evidence,scores,choose,stats,report
from learner_boundary_experts import PHONES
def emit(tag,**x):print(tag,json.dumps(x,allow_nan=False),flush=True)
def upper(k,n,alpha):
    return float(beta.ppf(1-alpha,k+1,n-k)) if k<n else 1.
def risk_policy(arms,alt,E,Y,S,c,d):
    # Predetermined thresholds and rules; union bound over all tests.
    # Risk unit is a speaker with ANY wrong alert in the observed evaluation exposure.
    # This is not per-phone precision and requires exchangeable independent speakers.
    grid=np.array([.05,.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.95,.97,.99,.995,.999])
    alpha=.05/(len(arms)*len(grid))
    exact=(Y!=E)&(alt==Y);clean=Y==E;event=~clean
    speakers=np.unique(S[c]);ns=len(speakers);candidates=[]
    for name,score in arms.items():
        for t in grid:
            bad=sum(bool(((score[c]>=t)&~exact[c]&(S[c]==s)).any()) for s in speakers)
            u=upper(bad,ns,alpha)
            if u<=.05:
                m=stats(score[c],exact[c],event[c],clean[c],S[c],t)
                if m["alerts"]>=20 and m["true_speakers"]>=3:candidates.append((m["tp"],name,float(t),u))
    minimum=int(np.ceil(np.log(alpha)/np.log(.95)))
    emit("QUEUE_RISK_FEASIBILITY",cal_speakers=ns,fixed_tests=len(arms)*len(grid),alpha_per_test=alpha,
         best_possible_upper_risk=upper(0,ns,alpha),minimum_independent_speakers_if_zero_bad=minimum,
         candidate_count=len(candidates),scope="simultaneous one-sided binomial speaker-risk screen; no per-alert guarantee; reused development speakers",release_approved=False)
    if candidates:
        _,name,t,u=max(candidates)
        emit("QUEUE_RISK_CANDIDATE",arm=name,threshold=t,cal_upper=u,
             development=stats(arms[name][d],exact[d],event[d],clean[d],S[d],t),release_approved=False)
def run(work,epochs):
    z,(f,c,d)=collect(work);X,E,Y,S=[z[k] for k in ("X","E","Y","S")]
    assert len(set(E))==39
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    raw=np.zeros((len(E),79),dtype="f");cover=np.zeros(len(E),int)
    for tr,va in GroupKFold(3).split(f,groups=S[f]):
        m,Z=fit(X,E,Y,f[tr],epochs);raw[f[va]]=evidence(m,Z,E,f[va]);cover[f[va]]+=1;del m,Z
    assert (cover[f]==1).all()
    m,Z=fit(X,E,Y,f,epochs);raw[np.r_[c,d]]=evidence(m,Z,E,np.r_[c,d]);del m,Z
    assert np.isfinite(raw).all()
    alt,base,F,full,pv,det=scores(raw,E);exact=(E!=Y)&(alt==Y)
    # Missing-feature rate supplies acoustic quality proxy; not signal-quality ground truth.
    F=np.c_[F,np.isnan(X).mean(1)]
    arms={"product":base["product"],"conditional_product":base["conditional_product"]}
    for name,m in [("pooled_exact_lr",make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400))),
                   ("pooled_exact_hgb",HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=6,random_state=762))]:
        m.fit(F[f],exact[f]);arms[name]=m.predict_proba(F)[:,1]
    for name,score in arms.items():
        report(name,score,alt,E,Y,S,c,d,"all39_global")
        event=E!=Y;clean=E==Y
        gate,front=choose(score[c],exact[c],event[c],clean[c],S[c])
        # Expected-specific thresholds remain a single simultaneous all-phone policy.
        # Do not infer that per-phone passing implies pooled passing.
        for goal,policy in ((.95,"strict"),(.85,"intermediate")):
            alert=np.full(len(d),-np.inf);thresholds={};eligible=0
            for k in range(39):
                ci=c[E[c]==k];di=np.flatnonzero(E[d]==k)
                if (event[ci]).sum()<30 or clean[ci].sum()<100:continue
                eligible+=1
                g,_=choose(score[ci],exact[ci],event[ci],clean[ci],S[ci],goal=goal,far=.002,min_alerts=20)
                if g:
                    thresholds[PHONES[k]]=g[0];alert[di]=np.where(score[d[di]]>=g[0],1.,-np.inf)
            emit("QUEUE_POOLED_POLICY",arm=name,policy=policy,eligible_expected_phones=eligible,accepted_expected_phones=len(thresholds),
                 development=stats(alert,exact[d],event[d],clean[d],S[d],.5),release_approved=False)
        for k in range(39):
            di=d[E[d]==k];ci=c[E[c]==k];ev=E[di]!=Y[di]
            if not len(di):continue
            emit("QUEUE_PHONE_SUPPORT",arm=name,expected=PHONES[k],fit_errors=int(((E[f]==k)&(E[f]!=Y[f])).sum()),
                 cal_errors=int((E[ci]!=Y[ci]).sum()),dev_errors=int(ev.sum()),dev_clean=int((~ev).sum()),
                 masked_top1=int((exact[di]).sum()),unmasked_top1=int((ev&(full[di]==Y[di])).sum()),
                 global_frontier=stats(score[di],exact[di],ev,~ev,S[di],front[0]) if front else None)
    risk_policy(arms,alt,E,Y,S,c,d)
    emit("QUEUE_ALL39_COMPLETE",scope="speaker-separated reused development only",release_approved=False)
def selftest():
    assert abs(upper(0,59,.05)-(1-.05**(1/59)))<1e-9
    assert upper(5,5,.05)==1.
    assert upper(0,6,.05)>.05
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--epochs",type=int,default=12);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest();run(a.work,a.epochs)
