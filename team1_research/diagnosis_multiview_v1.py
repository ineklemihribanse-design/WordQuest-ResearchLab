"""Research: boundary-robust detection and exact substitution identity.
Automatic boundaries only. No learner audio/weights exported. Not release approval.
"""
import argparse
import json
import unittest
import numpy as np


def evidence(p, centers, lo, hi, expected):
    """Three fixed windows; return baseline and robust acoustic evidence."""
    p = np.asarray(p, dtype=float)
    t = np.asarray(centers, dtype=float)
    if (p.ndim != 2 or p.shape[0] != len(t) or p.shape[1] < 2 or
        not np.isfinite(p).all() or (p < 0).any() or not np.isfinite(t).all() or
        not 0 <= expected < p.shape[1] or not 0 <= lo < hi):
        raise ValueError('invalid evidence')
    width = hi-lo
    windows = [(lo,hi),(lo+.2*width,hi-.2*width),(max(0,lo-.02),hi+.02)]
    means=[]
    for a,b in windows:
        z=p[(t>=a)&(t<b)]
        if len(z)==0: return None
        means.append(z.mean(0))
    m=np.stack(means); eps=1e-12
    rivals=np.log(np.maximum(m,eps))-np.log(np.maximum(m[:,expected:expected+1],eps))
    rivals[:,expected]=-np.inf
    base=int(rivals[0].argmax()); robust=int(np.median(rivals[:,np.arange(p.shape[1])!=expected],axis=0).argmax())
    ids=np.flatnonzero(np.arange(p.shape[1])!=expected); robust=int(ids[robust])
    candidates=tuple(int(i) for i in np.argsort(-rivals[0],kind='stable')[:min(3,p.shape[1]-1)])
    # Max rival per view detects a deviation; the same rival across views diagnoses it.
    return dict(base=base,base_score=float(rivals[0,base]),robust=robust,
                detection_score=float(np.min(np.max(rivals,axis=1))),
                exact_score=float(np.min(rivals[:,robust])),
                agreement=int(np.sum(rivals.argmax(1)==robust)),top3=candidates)


def measure(rows, key, threshold, exact):
    event=sum(e!=y for e,y,z in rows); clean=len(rows)-event
    alerts=tp=fp_clean=wrong_identity=0
    for e,y,z in rows:
        if z is None or threshold is None or z[key]<threshold: continue
        alerts+=1
        if e==y: fp_clean+=1
        elif not exact or z['base' if key=='base_score' else 'robust']==y: tp+=1
        else: wrong_identity+=1
    return dict(events=event,clean=clean,alerts=alerts,tp=tp,wrong_identity=wrong_identity,
                precision=tp/alerts if alerts else None,recall=tp/event if event else None,
                clean_far=fp_clean/clean if clean else None)


def choose(rows,key,exact):
    # Exact tied score sweep, calibration only. No-alert is not a pass.
    ranked=sorted(((z[key],e,y,z) for e,y,z in rows if z is not None),key=lambda r:-r[0])
    nclean=sum(e==y for e,y,z in rows); best=None; tp=fp=0
    if not nclean: return None
    for i,(score,e,y,z) in enumerate(ranked):
        fp+=e==y; tp+=e!=y and (not exact or z['base' if key=='base_score' else 'robust']==y)
        n=i+1
        if n<len(ranked) and ranked[n][0]==score: continue
        if n>=20 and tp/n>=.95 and fp/nclean<=.002:
            if best is None or tp>best[0]: best=(tp,score)
    return None if best is None else best[1]


def collect(work,n):
    import math
    import torch
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from learner_boundary_experts import acquire,parse,SPLIT
    from ctc_event_hard_negatives import canonical,get_model
    ex,m,ids,blank,stride,rf=get_model(); rows={'cal':[],'dev':[]}
    for g,a,w,sp in acquire(work,n):
        if SPLIT[sp] not in rows: continue
        auto=parse(a.read_text(encoding='utf-8-sig')); gold=parse(g.read_text(encoding='utf-8-sig'))
        c=canonical(gold,auto)
        if c is None or not auto: continue
        ref,_=c; sr,x=wavfile.read(w)
        if sr<=0 or x.ndim!=1 or x.dtype!=np.int16: continue
        x=x.astype('f')/32768
        if sr!=16000:
            k=math.gcd(sr,16000);x=resample_poly(x,16000//k,sr//k).astype('f')
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all(): continue
        with torch.inference_mode(): p=m(**ex(x,sampling_rate=16000,return_tensors='pt')).logits[0].softmax(-1).numpy()[:,ids]
        t=(np.arange(len(p))*stride+(rf-1)/2)/16000
        for i,r in enumerate(ref):
            if r[3] not in ('none','substitution') or min(r[1],r[2])<0: continue
            lo,hi=auto[i][4:6]; z=None
            if 0<=lo<hi<=len(x)/16000+.02 and hi-lo<=1.5: z=evidence(p,t,lo,hi,r[1])
            rows[SPLIT[sp]].append((r[1],r[2],z))
    return rows


def run(rows):
    cal,dev=rows['cal'],rows['dev']
    if min(sum(e!=y for e,y,z in part) for part in (cal,dev))<20: raise ValueError('insufficient events')
    for name,key,exact in [('baseline_exact','base_score',True),('robust_detection','detection_score',False),('robust_exact','exact_score',True)]:
        t=choose(cal,key,exact)
        print('MULTIVIEW_RESULT',json.dumps(dict(arm=name,threshold=t,cal=measure(cal,key,t,exact),dev=measure(dev,key,t,exact),release_eligible=False),allow_nan=False),flush=True)
    events=[(e,y,z) for e,y,z in dev if e!=y]
    print('MULTIVIEW_CEILING',json.dumps(dict(events=len(events),baseline_correct=sum(z is not None and z['base']==y for e,y,z in events),top3_correct=sum(z is not None and y in z['top3'] for e,y,z in events),robust_correct=sum(z is not None and z['robust']==y for e,y,z in events),missing=sum(z is None for e,y,z in events),scope='reused L2-ARCTIC development, substitutions only; detection is not exact diagnosis',release_eligible=False)),flush=True)


class Tests(unittest.TestCase):
    def test_stable(self):
        z=evidence(np.tile([.1,.8,.1],(10,1)),np.arange(10)*.02,0,.18,0)
        self.assertEqual(z['robust'],1);self.assertEqual(z['agreement'],3)
    def test_empty_center(self):
        self.assertIsNone(evidence([[.1,.9]],[.01],0,.1,0))
    def test_invalid(self):
        with self.assertRaises(ValueError): evidence([[np.nan,.2]],[.01],0,.1,0)
    def test_wrong_identity_counts(self):
        z=dict(base=1,robust=1,base_score=2,exact_score=2,detection_score=2)
        rows=[(0,2,z),(0,0,z),(0,1,None)]
        self.assertEqual(measure(rows,'exact_score',1,True)['tp'],0)
        self.assertEqual(measure(rows,'exact_score',1,True)['wrong_identity'],1)
        self.assertEqual(measure(rows,'detection_score',1,False)['recall'],.5)
    def test_no_alert_not_success(self):
        self.assertIsNone(measure([(0,1,None)],'exact_score',None,True)['precision'])
    def test_calibration(self):
        z=dict(base=1,robust=1,base_score=2,exact_score=2,detection_score=2)
        rows=[(0,1,z)]*20+[(0,0,None)]*500
        self.assertEqual(choose(rows,'exact_score',True),2)
    def test_tied_false_alert(self):
        z=dict(base=1,robust=1,base_score=2,exact_score=2,detection_score=2)
        self.assertIsNone(choose([(0,1,z)]*20+[(0,0,z)]*2,'exact_score',True))


if __name__=='__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--work',type=Path);parser.add_argument('--per-speaker',type=int,default=20);args=parser.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful(): raise SystemExit(1)
    if args.work:
        args.work.mkdir(parents=True,exist_ok=True);run(collect(args.work,args.per_speaker))
