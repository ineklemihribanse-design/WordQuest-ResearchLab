"""Research-only evaluator for five-rater phone error detection.
Inputs are local, aggregate output only. Does not evaluate replacement identity.
No threshold selection here: caller supplies a frozen calibration threshold.
Speaker bootstrap intervals are descriptive on reused development data.
"""
import numpy as np


def evaluate(votes, score, speakers, expected, threshold, *, bootstrap=500):
    y=np.asarray(votes,dtype=float); q=np.asarray(score,dtype=float)
    s=np.asarray(speakers); p=np.asarray(expected)
    n=len(q)
    if y.shape!=(n,3) or q.shape!=(n,) or s.shape!=(n,) or p.shape!=(n,) or not n:
        raise ValueError('shape')
    if not np.isfinite(y).all() or (y<0).any() or not np.allclose(y.sum(1),1,atol=1e-7) or not np.allclose(y*5,np.round(y*5),atol=1e-6):
        raise ValueError('five votes required')
    if np.isnan(q).any() or np.isposinf(q).any() or ((q[np.isfinite(q)]<0)|(q[np.isfinite(q)]>1)).any():
        raise ValueError('scores must be probabilities or -inf abstention')
    if type(bootstrap) is not int or bootstrap<0 or bootstrap>5000:
        raise ValueError('bootstrap count')
    if threshold is not None and (not np.isfinite(threshold) or not 0<=threshold<=1):
        raise ValueError('threshold')
    if p.dtype.kind not in 'iu' or (p<0).any() or (p>=39).any():raise ValueError('expected phone IDs')
    counts=np.rint(y*5).astype(int); bad=counts[:,0]; accent=(bad==0)&(counts[:,1]>0)
    clean=bad==0; majority=bad>=3; unanimous=bad==5; disputed=(bad>0)&(bad<3)
    alert=np.isfinite(q)&(q>=threshold) if threshold is not None else np.zeros(n,bool)
    def frac(a,b):return int(a)/int(b) if b else None
    def metrics(ix):
        a=alert[ix]; c=clean[ix]; m=majority[ix]; u=unanimous[ix]; v=accent[ix]; d=disputed[ix]
        return dict(slots=len(ix),coverage=int(np.isfinite(q[ix]).sum()),alerts=int(a.sum()),majority_errors=int(m.sum()),unanimous_errors=int(u.sum()),clean=int(c.sum()),acceptable_accent=int(v.sum()),disputed=int(d.sum()),
            true_alerts=int((a&m).sum()),clean_false_alerts=int((a&c).sum()),disputed_alerts=int((a&d).sum()),
            precision=frac((a&m).sum(),a.sum()),recall=frac((a&m).sum(),m.sum()),unanimous_recall=frac((a&u).sum(),u.sum()),clean_far=frac((a&c).sum(),c.sum()),accent_far=frac((a&v).sum(),v.sum()))
    total=metrics(np.arange(n)); groups=[np.flatnonzero(s==k) for k in np.unique(s)]
    keys=('precision','recall','clean_far','accent_far'); vals={k:[] for k in keys}
    rng=np.random.default_rng(762)
    for _ in range(bootstrap):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]); m=metrics(ix)
        for k in keys:
            if m[k] is not None:vals[k].append(m[k])
    intervals={k:dict(interval=np.quantile(v,[.025,.975]).tolist() if v else None,defined=len(v),total=bootstrap) for k,v in vals.items()}
    # Sparse/undefined slices are visible and never deemed passed. Point thresholds
    # are only diagnostics, not independent acceptance or a confidence guarantee.
    per_phone={str(int(k)):metrics(np.flatnonzero(p==k)) for k in np.unique(p)}
    gates=(total['precision'],total['recall'],total['clean_far'],total['accent_far'])
    point=all(v is not None for v in gates) and gates[0]>=.95 and gates[1]>=.70 and gates[2]<=.002 and gates[3]<=.002
    return dict(total=total,per_phone=per_phone,speakers=len(groups),cluster_intervals=intervals,point_targets_met=bool(point),exact_identity_evaluated=False,release_eligible=False)
