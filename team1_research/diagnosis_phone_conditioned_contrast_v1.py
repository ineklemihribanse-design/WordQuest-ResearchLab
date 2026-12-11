"""Fit-only expected-phone contrastive likelihood ratio.
Use shared independent acoustic collector; compare raw and phone-conditioned
regularized likelihood ratios, no HuBERT retraining. Noncommercial L2 research.
Per-direction support required; no untrained direction silently approved."""
import argparse,collections,json,sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from learner_boundary_experts import SPLIT,PHONES
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def run(rows):
    S=np.array([r[0] for r in rows]);E=np.array([r[1] for r in rows]);Y=np.array([r[2] for r in rows]);part=np.array([SPLIT[s] for s in S]);T=E!=Y;C=~T
    f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    valid=np.array([r[3] is not None and r[4] is not None for r in rows])
    ix=np.flatnonzero(valid);X=np.zeros((len(rows),51));P=np.zeros((len(rows),39))
    X[ix]=np.stack([rows[i][4] for i in ix]);P[ix]=np.stack([rows[i][3] for i in ix])
    L=np.log(np.maximum(P,1e-12))
    # Per expected phone: use actual error/clean data, not pooled one-hot-only classifier.
    # Predict probability of error with a distinct conditional discriminant per phone.
    scores={name:np.full(len(rows),-np.inf) for name in ("raw","conditional_acoustic","conditional_acoustic_ctc")}
    pred=np.full(len(rows),-1)
    for i in ix:
        alt=np.argsort(-P[i]);pred[i]=next(j for j in alt if j!=E[i]);scores["raw"][i]=L[i,pred[i]]-L[i,E[i]]
    for e in range(39):
        fit=f[(E[f]==e)&valid[f]];held=ix[E[ix]==e]
        pos=int(T[fit].sum());neg=len(fit)-pos
        if pos<12 or neg<30 or len(set(S[fit][T[fit]]))<3 or len(set(S[fit][C[fit]]))<3:
            emit("CONTRAST_SUPPORT",phone=PHONES[e],positive=pos,negative=neg,trained=False);continue
        for name,Z in (("conditional_acoustic",X),("conditional_acoustic_ctc",np.c_[X,L])):
            scale=StandardScaler().fit(Z[fit]);model=LogisticRegression(C=.1,class_weight="balanced",max_iter=400,random_state=762)
            model.fit(scale.transform(Z[fit]),T[fit]);scores[name][held]=model.decision_function(scale.transform(Z[held]))
        emit("CONTRAST_SUPPORT",phone=PHONES[e],positive=pos,negative=neg,trained=True)
    for arm,Q in scores.items():
        for task,exact in (("detect",T),("exact",T&(pred==Y))):
            gate,front=choose(Q[c],exact[c],T[c],C[c],S[c])
            emit("CONTRAST_RESULT",arm=arm,task=task,dev_errors=int(T[d].sum()),dev_supported_errors=int((np.isfinite(Q[d])&T[d]).sum()),dev_supported_clean=int((np.isfinite(Q[d])&C[d]).sum()),cal_gate=gate,dev_gate=stats(Q[d],exact[d],T[d],C[d],S[d],gate[0]) if gate else None,cal_frontier=front,dev_frontier=stats(Q[d],exact[d],T[d],C[d],S[d],front[0]) if front else None,release_eligible=False)
    emit("CONTRAST_TERMINAL",scope="conditional per-phone decision models, fixed support rules and pooled calibration, reused research cohort, no independent approval",release_eligible=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--collector",type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.collector));from diagnosis_acoustic_rerank_v1 import collect
    a.work.mkdir(parents=True,exist_ok=True);run(collect(a.work,20))
