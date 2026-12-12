"""Research-only edit arbitration; calibrated probabilities required.
Not a released diagnosis policy. No raw audio or student identity.
"""
import math
import unittest

KINDS = ('sub', 'del', 'ins')

def arbitrate(expected, candidates, thresholds, margin=0.1):
    """One canonical slot (expected phone), or one insertion gap (None).
    All candidates are (kind, observed_phone_tuple, calibrated score).
    Rival scores must use the same independently calibrated target.
    """
    if expected is not None and (type(expected) is not int or not 0 <= expected < 39):
        raise ValueError('invalid expected phone')
    if set(thresholds) != set(KINDS) or not all(math.isfinite(v) and 0 <= v <= 1 for v in thresholds.values()) or not math.isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError('invalid policy')
    seen = set(); ranked = []
    for kind, phones, score in candidates:
        if kind not in KINDS or not isinstance(phones, tuple) or not all(type(p) is int and 0 <= p < 39 for p in phones) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('invalid candidate')
        if not ((kind == 'ins' and expected is None and 1 <= len(phones) <= 3) or (kind == 'del' and expected is not None and not phones) or (kind == 'sub' and expected is not None and len(phones) == 1 and phones[0] != expected)):
            raise ValueError('candidate incompatible with slot')
        if (kind, phones) in seen: raise ValueError('duplicate candidate')
        seen.add((kind, phones)); ranked.append((score, kind, phones))
    ranked.sort(reverse=True)
    result = dict(decision='abstain', reason='no_candidate', event=None, release_eligible=False)
    if not ranked: return result
    score, kind, phones = ranked[0]
    if score < thresholds[kind]:
        return dict(result, reason='below_threshold')
    if len(ranked) > 1 and (score == ranked[1][0] or score - ranked[1][0] < margin):
        return dict(result, reason='ambiguous_rival')
    return dict(result, decision='research_candidate', reason='unique_candidate', event=(kind, phones))

class Tests(unittest.TestCase):
    def setUp(self): self.t = {'sub':.8,'del':.8,'ins':.8}
    def test_sub(self): self.assertEqual(arbitrate(0,[('sub',(1,),.95)],self.t)['event'],('sub',(1,)))
    def test_del(self): self.assertEqual(arbitrate(0,[('del',(),.95)],self.t)['event'],('del',()))
    def test_ins(self): self.assertEqual(arbitrate(None,[('ins',(1,2),.95)],self.t)['event'],('ins',(1,2)))
    def test_conflict(self): self.assertEqual(arbitrate(0,[('sub',(1,),.95),('del',(),.94)],self.t)['reason'],'ambiguous_rival')
    def test_other_sub(self): self.assertIsNone(arbitrate(0,[('sub',(1,),.95),('sub',(2,),.94)],self.t)['event'])
    def test_below(self): self.assertEqual(arbitrate(0,[('sub',(1,),.7)],self.t)['reason'],'below_threshold')
    def test_no_fallthrough(self): self.assertIsNone(arbitrate(0,[('del',(),.95),('sub',(1,),.85)],{'sub':.8,'del':.99,'ins':.8})['event'])
    def test_duplicate(self):
        with self.assertRaises(ValueError): arbitrate(0,[('del',(),.9),('del',(),.9)],self.t)
    def test_wrong_slot(self):
        with self.assertRaises(ValueError): arbitrate(None,[('del',(),.9)],self.t)
    def test_no_release(self): self.assertFalse(arbitrate(0,[('sub',(1,),.99)],self.t)['release_eligible'])
    def test_nan(self):
        with self.assertRaises(ValueError): arbitrate(0,[('del',(),float('nan'))],self.t)
    def test_empty(self): self.assertEqual(arbitrate(0,[],self.t)['reason'],'no_candidate')

if __name__ == '__main__': unittest.main(verbosity=2)
