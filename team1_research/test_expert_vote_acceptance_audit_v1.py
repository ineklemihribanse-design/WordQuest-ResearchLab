import unittest
import numpy as np
from expert_vote_acceptance_audit_v1 import evaluate
class Tests(unittest.TestCase):
    def setUp(self):
        self.y=np.array([[1,0,0],[.6,.2,.2],[.2,.4,.4],[0,.4,.6],[0,0,1]])
        self.q=np.array([.9,.8,.7,.6,-np.inf]);self.s=np.array(['a','a','b','b','c']);self.p=np.array([0,1,1,0,2])
    def check(self,**kw):
        args=dict(votes=self.y,score=self.q,speakers=self.s,expected=self.p,threshold=.5,bootstrap=10);args.update(kw);return evaluate(**args)
    def test_counts(self):
        m=self.check()['total'];self.assertEqual((m['alerts'],m['true_alerts'],m['clean_false_alerts'],m['disputed_alerts']),(4,2,1,1));self.assertEqual(m['precision'],.5);self.assertEqual(m['accent_far'],1)
    def test_missing_remains(self):self.assertEqual(self.check()['total']['coverage'],4);self.assertEqual(self.check()['total']['clean'],2)
    def test_no_alert(self):self.assertIsNone(self.check(threshold=None)['total']['precision']);self.assertFalse(self.check(threshold=None)['point_targets_met'])
    def test_vote_validation(self):
        y=self.y.copy();y[0]=[.9,.1,0]
        with self.assertRaises(ValueError):self.check(votes=y)
    def test_bad_score(self):
        with self.assertRaises(ValueError):self.check(score=[.9,.8,.7,.6,np.nan])
    def test_phone(self):self.assertIsNone(self.check()['per_phone']['2']['recall'])
    def test_bootstrap(self):self.assertEqual(self.check()['cluster_intervals']['precision']['total'],10)
    def test_no_release(self):self.assertFalse(self.check()['release_eligible']);self.assertFalse(self.check()['exact_identity_evaluated'])
    def test_unanimous_separate(self):self.assertEqual(self.check(threshold=.85)['total']['unanimous_recall'],1);self.assertEqual(self.check(threshold=.85)['total']['recall'],.5)
    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):self.check(threshold=-1)
if __name__=='__main__':unittest.main(verbosity=2)
