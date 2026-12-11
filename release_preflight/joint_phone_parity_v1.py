"""Research-only numerical parity checks for matched phoneme logits.
No raw arrays are exported. Thresholds are provisional, not product acceptance.
"""
import unittest
import numpy as np


def compare(reference, candidate, *, blank_id, atol=1e-5, rtol=1e-4):
    a, b = np.asarray(reference), np.asarray(candidate)
    if (a.shape != b.shape or a.ndim != 3 or a.shape[0] != 1 or
            a.shape[1] == 0 or a.shape[2] < 2 or
            a.dtype.kind != 'f' or b.dtype.kind != 'f' or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('incompatible logits')
    if type(blank_id) is not int or not 0 <= blank_id < a.shape[2]:
        raise ValueError('explicit blank ID required')
    if not all(np.isfinite(v) and 0 <= v <= .01 for v in (atol, rtol)):
        raise ValueError('invalid tolerance')
    a, b = a.astype(np.float64), b.astype(np.float64)
    diff = np.abs(a-b)
    if not np.isfinite(diff).all():
        raise ValueError('nonfinite difference')
    x, y = a.argmax(-1).ravel(), b.argmax(-1).ravel()
    def collapse(ids):
        return [int(v) for i, v in enumerate(ids)
                if v != blank_id and (i == 0 or v != ids[i-1])]
    numeric = bool((diff <= atol + rtol*np.abs(a)).all())
    frame_equal = bool(np.array_equal(x, y))
    ctc_equal = collapse(x) == collapse(y)
    return dict(frames=int(a.shape[1]), max_abs=float(diff.max()),
                mean_abs=float(diff.mean()), frame_mismatches=int((x != y).sum()),
                ctc_equal=ctc_equal, numeric_within_tolerance=numeric,
                research_parity=numeric and frame_equal and ctc_equal,
                release_eligible=False)


class Tests(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[[3., 1., 0.], [0., 3., 1.], [0., 1., 3.]]], dtype=np.float32)
    def cmp(self, b, **kw):
        return compare(self.a, b, blank_id=0, **kw)
    def test_exact(self): self.assertTrue(self.cmp(self.a)['research_parity'])
    def test_small_drift(self): self.assertTrue(self.cmp(self.a+1e-6)['research_parity'])
    def test_large_drift(self): self.assertFalse(self.cmp(self.a+.1)['research_parity'])
    def test_argmax_flip(self):
        b=self.a.copy(); b[0,1]=[3.,0.,1.]
        r=self.cmp(b); self.assertEqual(r['frame_mismatches'],1); self.assertFalse(r['ctc_equal'])
    def test_tie_flip(self):
        a=np.array([[[0.,1.,1.000001]]]); b=np.array([[[0.,1.000001,1.]]])
        r=compare(a,b,blank_id=0); self.assertTrue(r['numeric_within_tolerance']); self.assertFalse(r['research_parity'])
    def test_nan(self):
        b=self.a.copy(); b[0,0,0]=np.nan
        with self.assertRaises(ValueError): self.cmp(b)
    def test_shape(self):
        with self.assertRaises(ValueError): self.cmp(self.a[:,:,:2])
    def test_blank(self):
        with self.assertRaises(ValueError): compare(self.a,self.a,blank_id=-1)
    def test_tolerance(self):
        with self.assertRaises(ValueError): self.cmp(self.a,atol=.1)
    def test_no_release(self): self.assertFalse(self.cmp(self.a)['release_eligible'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
