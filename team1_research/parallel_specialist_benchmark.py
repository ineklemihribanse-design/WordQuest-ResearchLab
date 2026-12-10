"""Independent B/DecisionLab benchmark. L2-ARCTIC research only.
Fit-speaker crossfit calibration; untouched cal threshold, reused dev evaluation.
No release claim, no row/weight exports. Substitutions only.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
from scipy.stats import beta
from b_subregion_rival import collect
from learner_boundary_experts import PHONES
from decisionlab_score_audit import choose,stats

def emit(tag,**data):
    print(tag,json.dumps(data,allow_nan=False),flush=True)

def estimator(kind):
    imp=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True)
    if kind=="lr":
        return make_pipeline(imp,StandardScaler(),LogisticRegression(C=.1,max_iter=500,random_state=762))
    if kind=="mlp":
        return make_pipeline(imp,StandardScaler(),MLPClassifier(hidden_layer_sizes=(64,32),max_iter=60,random_state=762,early_stopping=False))
    if kind=="hgb":
        return make_pipeline(imp,HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,l2_regularization=5,random_state=762))
    raise ValueError(kind)

def bank_predict(X,E,Y,train,test,kind):
    # Train an independent expected-phone specialist. No silent fallback:
    # unsupported experts abstain. Probability columns represent observed phones.
    out=np.zeros((len(test),39),dtype=np.float32)
    supported=np.zeros(len(test),dtype=bool)
    for k in range(39):
        tr=train[E[train]==k]
        ix=np.flatnonzero(E[test]==k)
        if not len(ix) or len(tr)<30 or len(np.unique(Y[tr]))<2 or (Y[tr]!=k).sum()<5 or (Y[tr]==k).sum()<10:
            continue
        m=estimator(kind).fit(X[tr],Y[tr])
        out[np.ix_(ix,m.classes_)]=m.predict_proba(X[test[ix]])
        supported[ix]=True
    return out,supported

def evidence(p,s,E):
    idx=np.arange(len(E))
    q=p.copy();q[idx,E]=0
    alt=q.argmax(1)
    exact_score=q[idx,alt]
    err_score=1-p[idx,E]
    return alt,np.where(s,exact_score,-np.inf),np.where(s,err_score,-np.inf)

def assess(name,score,truth,event,clean,S,c,d):
    for far in (.002,.01):
        gate,front=choose(score[c],truth[c],event[c],clean[c],S[c],goal=.90,far=far)
        t=gate[0] if gate else np.inf
        raw=stats(score[d],truth[d],event[d],clean[d],S[d],t)
        # Descriptive, not a confidence bound or final test.
        emit("PARALLEL_B_DECISION",arm=name,far_target=far,cal_gate=gate[1] if gate else None,
             dev=raw,frontier_dev=stats(score[d],truth[d],event[d],clean[d],S[d],front[0]) if front else None,
             cal_threshold=gate[0] if gate else None,dev_abstain=int((~np.isfinite(score[d])).sum()),
             cal_speakers=len(set(S[c])),dev_speakers=len(set(S[d])),release_approved=False)

def calibrators(x,y):
    if len(np.unique(y))<2 or len(x)<40:return {}
    q=np.clip(x,1e-6,1-1e-6)
    logit=np.log(q/(1-q))[:,None]
    b=np.c_[np.log(q),-np.log1p(-q)]
    return {
      "platt":(LogisticRegression(C=1.,max_iter=400).fit(logit,y),lambda p:np.log(p/(1-p))[:,None]),
      "beta":(LogisticRegression(C=1.,max_iter=400).fit(b,y),lambda p:np.c_[np.log(p),-np.log1p(-p)]),
      "isotonic":(IsotonicRegression(out_of_bounds="clip").fit(q,y),None)
    }

def run(z,parts,kind):
    X,E,Y,S=[z[k] for k in ("X","E","Y","S")]
    f,c,d=parts
    assert all(not set(S[a])&set(S[b]) for a,b in ((f,c),(f,d),(c,d)))
    oof=np.zeros((len(f),39),dtype=np.float32);ok=np.zeros(len(f),bool);cover=np.zeros(len(f),int)
    for tr,va in GroupKFold(3).split(f,groups=S[f]):
        oof[va],ok[va]=bank_predict(X,E,Y,f[tr],f[va],kind);cover[va]+=1
    assert (cover==1).all()
    h=np.r_[c,d];p,s=bank_predict(X,E,Y,f,h,kind)
    alt,ex,det=evidence(p,s,E[h]);oa,ox,od=evidence(oof,ok,E[f])
    true=E!=Y;clean=~true
    emit("PARALLEL_B_SUPPORT",arm=kind,fit_speakers=len(set(S[f])),cal_speakers=len(set(S[c])),dev_speakers=len(set(S[d])),
         supported_phones=[PHONES[k] for k in range(39) if (s&(E[h]==k)).any()],fit_oof_coverage=float(ok.mean()),held_coverage=float(s.mean()))
    for label,raw,fitraw,truthfit,truthheld in (
       ("exact",ex,ox,(E[f]!=Y[f])&(oa==Y[f]),(E[h]!=Y[h])&(alt==Y[h])),
       ("detection",det,od,E[f]!=Y[f],E[h]!=Y[h])):
        fulltruth=np.zeros(len(E),bool);fulltruth[h]=truthheld
        full=np.full(len(E),-np.inf);full[h]=raw
        assess(kind+"_"+label+"_raw",full,fulltruth,true,clean,S,c,d)
        v=np.isfinite(fitraw);m=np.isfinite(raw)
        for key,(cal,fn) in calibrators(fitraw[v],truthfit[v]).items():
            q=np.clip(raw[m],1e-6,1-1e-6)
            pp=cal.predict(q) if fn is None else cal.predict_proba(fn(q))[:,1]
            full=np.full(len(E),-np.inf);full[h[m]]=pp
            assess(kind+"_"+label+"_"+key,full,fulltruth,true,clean,S,c,d)
            dm=m[len(c):]
            if dm.any():
                y=truthheld[len(c):][dm];qdev=full[d][dm]
                emit("PARALLEL_CALIBRATION",arm=kind+"_"+label+"_"+key,brier=float(brier_score_loss(y,qdev)),
                     logloss=float(log_loss(y,np.clip(qdev,1e-8,1-1e-8),labels=[False,True])),dev_supported=int(dm.sum()))
    for k in range(39):
        ix=np.flatnonzero(E[h[len(c):]]==k)
        if not len(ix):continue
        di=d[ix];sup=s[len(c):][ix];truth=true[di]
        emit("PARALLEL_PHONE",arm=kind,phone=PHONES[k],events=int(truth.sum()),clean=int((~truth).sum()),
            supported=int(sup.sum()),correct_alternative=int((truth&sup&(alt[len(c):][ix]==Y[di])).sum()))
def selftest():
    p=np.zeros((3,39));p[0,0]=.7;p[0,1]=.3;p[1,2]=.6;p[1,0]=.4
    a,b,c=evidence(p,np.array([True,True,False]),np.array([0,0,0]))
    assert a[:2].tolist()==[1,2] and np.allclose(b[:2],[.3,.6]) and not np.isfinite(b[2])
    assert not np.isfinite(c[2])
    assert calibrators(np.array([.1,.2]),np.array([False,True]))=={}
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);args=ap.parse_args()
    args.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    z,parts=collect(args.work)
    for kind in ("lr","mlp","hgb"):run(z,parts,kind)
    emit("PARALLEL_B_COMPLETE",scope="reused development speakers; no insertion/deletion; research only",release_approved=False)
