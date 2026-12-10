"""Research-only quality gates. Candidate selection on calibration, independent audit.
Exact one-sided binomial bounds assume independent units; group-any-error is a
different conservative endpoint, not a frame-level confidence interval.
Never authorize release from public/synthetic/dev evidence.
"""
import math,unittest
import numpy as np
from scipy.stats import beta

def upper(errors,total,alpha=.05):
    if not 0<=errors<=total or not 0<alpha<1:raise ValueError('invalid count or alpha')
    if total==0:return None
    if errors==total:return 1.
    return float(beta.ppf(1-alpha,errors+1,total-errors))
def lower(success,total,alpha=.05):
    u=upper(total-success,total,alpha)
    return None if u is None else 1-u

def selective(y,decision,accepted,groups=None,alpha=.05):
    y=np.asarray(y);decision=np.asarray(decision);a=np.asarray(accepted,dtype=bool)
    assert y.shape==decision.shape==a.shape and y.ndim==1
    n=int(a.sum());e=int((a&(decision!=y)).sum())
    r=dict(total=len(y),accepted=n,errors=e,coverage=n/len(y) if len(y) else None,
           conditional_error=e/n if n else None,conditional_error_upper=upper(e,n,alpha) if groups is None else None)
    if groups is not None:
        g=np.asarray(groups);assert g.shape==y.shape
        selected=np.unique(g[a]);bad=sum(bool(np.any(a&(g==v)&(decision!=y))) for v in selected)
        r.update(accepted_groups=len(selected),groups_with_error=int(bad),group_any_error_upper=upper(int(bad),len(selected),alpha))
    return r

def select_threshold(y,decision,confidence,thresholds,risk=.02,alpha=.05,min_accepted=30,groups=None):
    # Bonferroni across predeclared thresholds. Group criterion is deliberately
    # any error within a selected group, not exchangeable individual decisions.
    thresholds=tuple(thresholds);assert thresholds
    rows=[]
    for t in thresholds:
        r=selective(y,decision,np.asarray(confidence)>=t,groups,alpha/len(thresholds))
        u=r.get('group_any_error_upper') if groups is not None else r['conditional_error_upper']
        n=r.get('accepted_groups',r['accepted'])
        if n>=min_accepted and u is not None and u<=risk:rows.append((t,r))
    if not rows:return dict(status='NO_FEASIBLE_THRESHOLD',threshold=None,release_eligible=False)
    t,r=max(rows,key=lambda z:(z[1]['accepted'],-z[0]))
    return dict(status='CALIBRATION_CANDIDATE',threshold=float(t),metrics=r,release_eligible=False)

def audit(y,decision,confidence,threshold,groups=None,risk=.02,alpha=.05,min_coverage=.8):
    if threshold is None:return dict(status='ABSTAIN_NO_CANDIDATE',release_eligible=False)
    r=selective(y,decision,np.asarray(confidence)>=threshold,groups,alpha)
    u=r.get('group_any_error_upper') if groups is not None else r['conditional_error_upper']
    return dict(status='DEVELOPMENT_GATE_PASS' if u is not None and u<=risk and r['coverage']>=min_coverage else 'DEVELOPMENT_GATE_FAIL',metrics=r,release_eligible=False)

def ece(y,p,bins=15):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    assert y.shape==p.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    if len(y)==0:return None
    idx=np.minimum((p*bins).astype(int),bins-1)
    return float(sum(np.mean(idx==i)*abs(y[idx==i].mean()-p[idx==i].mean()) for i in range(bins) if np.any(idx==i)))

class Tests(unittest.TestCase):
    def test_exact(self):
        self.assertAlmostEqual(upper(0,300),1-.05**(1/300))
        self.assertIsNone(upper(0,0));self.assertEqual(upper(10,10),1.)
    def test_empty(self):
        r=selective([1],[1],[False]);self.assertIsNone(r['conditional_error']);self.assertIsNone(r['conditional_error_upper'])
    def test_cluster(self):
        r=selective([1]*300,[1]*300,[True]*300,['one']*300)
        self.assertIsNone(r['conditional_error_upper']);self.assertAlmostEqual(r['group_any_error_upper'],.95)
    def test_multiplicity(self):
        r=select_threshold([1]*150,[1]*150,[1]*150,[.5,.6,.7],risk=.02)
        self.assertEqual(r['status'],'NO_FEASIBLE_THRESHOLD')
    def test_candidate(self):
        r=select_threshold([1]*1000,[1]*1000,[1]*1000,[.5,.6],risk=.02)
        self.assertEqual(r['status'],'CALIBRATION_CANDIDATE')
        self.assertEqual(audit([1]*1000,[1]*1000,[1]*1000,r['threshold'])['status'],'DEVELOPMENT_GATE_PASS')
    def test_coverage(self):
        self.assertEqual(audit([1]*1000,[1]*1000,[1]*10+[0]*990,.5)['status'],'DEVELOPMENT_GATE_FAIL')
    def test_ece(self):
        self.assertAlmostEqual(ece([0,1],[0,1]),0.)
if __name__=='__main__':unittest.main()
