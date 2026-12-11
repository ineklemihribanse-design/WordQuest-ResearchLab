"""Expected-phone-conditioned error detector, independent of rival selection.
Research on reused L2-ARCTIC only. No raw records, models, or weights exported.
"""
import argparse,json,unittest
from pathlib import Path
import numpy as np

def features(p,a,e):
    p=np.asarray(p,dtype=float);a=np.asarray(a,dtype=float)
    if p.shape!=(39,) or a.shape!=(51,) or not 0<=e<39 or not np.isfinite(p).all() or not np.isfinite(a).all() or (p<0).any():
        raise ValueError('invalid input')
    q=p/max(p.sum(),1e-12); log=np.log(np.maximum(q,1e-12))
    rivals=np.delete(log,e)
    onehot=np.eye(39)[e]
    return np.r_[a,log,onehot,log[e],rivals.max()-log[e],-np.sum(q*log),np.sort(rivals)[-1]-np.sort(rivals)[-2]]

def assess(score,pred,expected,observed):
    score=np.asarray(score,dtype=bool);expected=np.asarray(expected);observed=np.asarray(observed);pred=np.asarray(pred)
    err=expected!=observed; clean=~err; hit=score&err; exact=hit&(pred==observed)
    n=int(score.sum()); events=int(err.sum()); neg=int(clean.sum())
    return dict(alerts=n,events=events,clean=neg,detected=int(hit.sum()),exact=int(exact.sum()),
        wrong_identity=int((hit&~exact).sum()),clean_false_alerts=int((score&clean).sum()),
        detection_precision=float(hit.sum()/n) if n else None,exact_precision=float(exact.sum()/n) if n else None,
        detection_recall=float(hit.sum()/events) if events else None,exact_recall=float(exact.sum()/events) if events else None,
        clean_far=float((score&clean).sum()/neg) if neg else None)

def run(rows):
    from learner_boundary_experts import SPLIT
    from decisionlab_score_audit import choose
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    S=np.array([r[0] for r in rows]);E=np.array([r[1] for r in rows]);Y=np.array([r[2] for r in rows])
    event=E!=Y;clean=~event;part=np.array([SPLIT[s] for s in S])
    f,c,d=[np.flatnonzero(part==k) for k in ('fit','cal','dev')]
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    valid=np.array([r[3] is not None and r[4] is not None for r in rows])
    ix=np.flatnonzero(valid);ff=f[valid[f]];assert min(event[ff].sum(),event[c].sum(),event[d].sum())>=20
    X=np.zeros((len(rows),133))
    for i in ix: X[i]=features(rows[i][3],rows[i][4],int(E[i]))
    pred=np.full(len(rows),-1); base=np.full(len(rows),-np.inf)
    for i in ix:
        p=rows[i][3];alt=p.copy();alt[E[i]]=-1;pred[i]=alt.argmax()
        base[i]=np.log(max(p[pred[i]],1e-12))-np.log(max(p[E[i]],1e-12))
    arms={'baseline':base}
    for name,model in [('conditioned_lr',make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,class_weight='balanced',random_state=762))),
                       ('conditioned_hgb',HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=762))]:
        model.fit(X[ff],event[ff]);q=np.full(len(rows),-np.inf);q[ix]=model.predict_proba(X[ix])[:,1];arms[name]=q
    for name,q in arms.items():
        for objective,target in [('detect',event),('exact',event&(pred==Y))]:
            gate,front=choose(q[c],target[c],event[c],clean[c],S[c])
            for label,point in [('strict',gate),('frontier',front)]:
                threshold=point[0] if point else None
                def report(j):
                    a=np.isfinite(q[j])&(q[j]>=threshold) if threshold is not None else np.zeros(len(j),bool)
                    return assess(a,pred[j],E[j],Y[j])
                print('CONDITIONED_RESULT',json.dumps(dict(arm=name,objective=objective,policy=label,threshold=threshold,cal=report(c),dev=report(d),release_eligible=False),allow_nan=False),flush=True)
    print('CONDITIONED_TERMINAL',json.dumps(dict(fit_rows=len(ff),cal_rows=len(c),dev_rows=len(d),missing_dev=int((~valid[d]).sum()),scope='reused noncommercial L2 speakers; substitutions only; all arms exploratory; no independent acceptance',release_eligible=False)),flush=True)

class Tests(unittest.TestCase):
    def test_dim(self): self.assertEqual(features(np.ones(39)/39,np.zeros(51),0).shape,(133,))
    def test_invalid(self):
        with self.assertRaises(ValueError): features(np.zeros(38),np.zeros(51),0)
    def test_wrong_identity(self):
        r=assess([1,1,0],[2,1,1],[0,0,0],[1,0,1])
        self.assertEqual((r['detected'],r['exact'],r['wrong_identity'],r['clean_false_alerts']),(1,0,1,1))
    def test_abstain(self): self.assertIsNone(assess([0],[1],[0],[1])['exact_precision'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path);p.add_argument('--per-speaker',type=int,default=20);a=p.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.work:
        from diagnosis_acoustic_rerank_v1 import collect
        a.work.mkdir(parents=True,exist_ok=True);run(collect(a.work,a.per_speaker))
