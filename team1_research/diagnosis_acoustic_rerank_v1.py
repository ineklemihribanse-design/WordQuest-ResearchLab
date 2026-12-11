"""Independent acoustic reranker on matched L2-ARCTIC research utterances.
Frozen HuBERT; observed-phone classifier trained on fit speakers only.
Automatic windows only; gold labels are training/evaluation labels, not inputs.
CC BY-NC research; no audio, weights, speaker IDs or row predictions exported.
"""
import argparse, collections, json, math, unittest
from pathlib import Path
import numpy as np

def rank_scores(base, acoustic, expected, weight):
    a=np.asarray(base,dtype=float); b=np.asarray(acoustic,dtype=float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or not 0<=expected<len(a):
        raise ValueError('shape')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any() or not 0<=weight<=1:
        raise ValueError('invalid score')
    loga=np.log(np.maximum(a,1e-12)); logb=np.log(np.maximum(b,1e-12))
    fused=(1-weight)*loga+weight*logb
    rivals=np.argsort(-loga,kind='stable'); rivals=rivals[rivals!=expected][:5]
    candidate=int(rivals[np.argmax(fused[rivals])])
    return candidate,float(fused[candidate]-fused[expected])

def collect(work,n):
    import torch
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from learner_boundary_experts import acquire,parse,SPLIT,acoustic
    from ctc_event_hard_negatives import canonical,get_model
    torch.set_num_threads(2)
    ex,m,ids,blank,stride,rf=get_model()
    rows=[]; audit=collections.Counter()
    for g,a,w,sp in acquire(work,n):
        gold=parse(g.read_text(encoding='utf-8-sig')); auto=parse(a.read_text(encoding='utf-8-sig'))
        c=canonical(gold,auto)
        if c is None or not auto: audit['unmatched']+=1; continue
        ref,_=c
        sr,x=wavfile.read(w)
        if sr<=0 or x.ndim!=1 or x.dtype!=np.int16: audit['audio_invalid']+=1; continue
        x=x.astype('f')/32768
        if sr!=16000:
            k=math.gcd(sr,16000); x=resample_poly(x,16000//k,sr//k).astype('f')
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all(): audit['audio_invalid']+=1; continue
        with torch.inference_mode(): p=m(**ex(x,sampling_rate=16000,return_tensors='pt')).logits[0].softmax(-1).numpy()[:,ids]
        t=(np.arange(len(p))*stride+(rf-1)/2)/16000
        for i,r in enumerate(ref):
            if r[3] not in ('none','substitution') or min(r[1],r[2])<0: continue
            lo,hi=auto[i][4:6]; base=feat=None
            if 0<=lo<hi<=len(x)/16000 and hi-lo<=1.5:
                z=p[(t>=lo)&(t<hi)]
                if len(z):
                    feat=acoustic(x,lo,hi); base=z.mean(0)
                    if not np.isfinite(feat).all() or not np.isfinite(base).all(): base=feat=None
            rows.append((sp,r[1],r[2],base,feat))
        audit['used']+=1
    print('RERANK_DATA',json.dumps(dict(audit=audit,rows=len(rows),speakers=len({r[0] for r in rows}))),flush=True)
    return rows

def run(rows):
    from learner_boundary_experts import SPLIT,PHONES
    from decisionlab_score_audit import choose,stats
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    S=np.array([r[0] for r in rows]); E=np.array([r[1] for r in rows]); Y=np.array([r[2] for r in rows])
    part=np.array([SPLIT[s] for s in S]); event=E!=Y; clean=~event
    f,c,d=[np.flatnonzero(part==k) for k in ('fit','cal','dev')]
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    valid=np.array([r[3] is not None and r[4] is not None for r in rows])
    ff=f[valid[f]]; ix=np.flatnonzero(valid)
    assert len(ff)>100 and len(set(Y[ff]))>=2 and min(event[c].sum(),event[d].sum())>=20
    X=np.stack([rows[i][4] for i in ix]); F=np.stack([rows[i][4] for i in ff])
    for balance in (None,'balanced'):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400,class_weight=balance,random_state=762))
        model.fit(F,Y[ff])
        probs=np.zeros((len(rows),len(PHONES)))
        probs[np.ix_(ix,model.classes_.astype(int))]=model.predict_proba(X)
        for weight in ((0.,.25,.5,.75,1.) if balance is None else (.25,.5,.75,1.)):
            pred=np.full(len(rows),-1); score=np.full(len(rows),-np.inf)
            for i in ix: pred[i],score[i]=rank_scores(rows[i][3],probs[i],int(E[i]),weight)
            exact=event&(pred==Y)
            for target,correct in [('exact',exact),('detection',event)]:
                gate,front=choose(score[c],correct[c],event[c],clean[c],S[c])
                report=dict(balance=balance,weight=weight,target=target,dev_candidate_correct=int(exact[d].sum()),dev_errors=int(event[d].sum()),
                    dev_missing=int((~valid[d]).sum()),calibration_strict=gate,
                    dev_strict=stats(score[d],correct[d],event[d],clean[d],S[d],gate[0]) if gate else None,
                    calibration_frontier=front,dev_frontier=stats(score[d],correct[d],event[d],clean[d],S[d],front[0]) if front else None,release_eligible=False)
                print('RERANK_RESULT',json.dumps(report,allow_nan=False),flush=True)
    print('RERANK_TERMINAL',json.dumps(dict(scope='reused noncommercial L2 cohort; substitutions only; frozen top5 candidate set; no independent acceptance; multiple exploratory arms, no dev winner promoted',release_eligible=False)),flush=True)

class Tests(unittest.TestCase):
    def test_baseline(self): self.assertEqual(rank_scores([.1,.6,.3],[.1,.1,.8],0,0)[0],1)
    def test_rerank(self): self.assertEqual(rank_scores([.1,.6,.3],[.1,.1,.8],0,.5)[0],2)
    def test_expected_excluded(self): self.assertNotEqual(rank_scores([.9,.05,.05],[.99,.005,.005],0,.5)[0],0)
    def test_no_new_candidate(self): self.assertNotEqual(rank_scores([.1,.8,.7,.6,.5,.4,.01],[.1,.01,.01,.01,.01,.01,.99],0,1)[0],6)
    def test_invalid(self):
        with self.assertRaises(ValueError): rank_scores([.1,float('nan')],[.5,.5],0,.5)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path);p.add_argument('--per-speaker',type=int,default=20);a=p.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful(): raise SystemExit(1)
    if a.work:
        a.work.mkdir(parents=True,exist_ok=True);run(collect(a.work,a.per_speaker))
