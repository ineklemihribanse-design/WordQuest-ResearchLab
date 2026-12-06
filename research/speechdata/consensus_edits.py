"""Research-only exact-edit consensus for independently decoded phone sequences.
Agreement is a candidate screen, not a calibrated pronunciation diagnosis."""
import sys,pathlib,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from validate_private_phoneme_manifest import edits,phone_list

def consensus(references, first, second):
    if not isinstance(references,list) or not 1<=len(references)<=16 or not all(phone_list(r) for r in references):
        raise ValueError("invalid references")
    if first is None or second is None:
        return dict(status="abstain",reason="missing_model",candidates=[],release_approved=False)
    if not phone_list(first) or not phone_list(second):raise ValueError("invalid model sequence")
    # Do not infer a single canonical pronunciation when a licensed or
    # explicitly reviewed acceptable alternative fits either model.
    if any(first==r or second==r for r in references):
        return dict(status="abstain",reason="acceptable_reference_possible",candidates=[],release_approved=False)
    shared=None
    for ref in references:
        _,a,_=edits(ref,first);_,b,_=edits(ref,second)
        current=a&b
        shared=current if shared is None else shared&current
    # Reference index is not comparable across distinct reference sequences.
    # A multiple-reference prompt must be independently disambiguated first.
    if len({tuple(r) for r in references})>1:
        return dict(status="abstain",reason="reference_variant_ambiguous",candidates=[],release_approved=False)
    return dict(status="research_candidates" if shared else "abstain",
        reason="exact_event_intersection" if shared else "no_exact_consensus",
        candidates=[dict(kind=k,position=i,expected=e,observed=o) for k,i,e,o in sorted(shared or ())],
        release_approved=False)

class Tests(unittest.TestCase):
    def test_partial_agreement(self):
        # Same error at a single position, disagreement elsewhere.
        result=consensus([["θ","æ","t"]],["t","ɛ","t"],["t","æ","t"])
        self.assertEqual(result["candidates"],[dict(kind="substitution",position=0,expected="θ",observed="t")])
        self.assertFalse(result["release_approved"])
    def test_repeated_phone(self):
        result=consensus([["t","t"]],["t"],["t"])
        self.assertEqual(result["candidates"],[])
    def test_variant_and_missing(self):
        self.assertEqual(consensus([["θ","ɪ"],["θ","i"]],["θ","ɪ"],["t","ɪ"])["reason"],"acceptable_reference_possible")
        self.assertEqual(consensus([["θ"]],None,["t"])["reason"],"missing_model")
    def test_deletion_insertion(self):
        self.assertEqual(consensus([["θ","æ","t"]],["θ","t"],["θ","t"])["candidates"][0]["kind"],"deletion")
        self.assertEqual(consensus([["θ","t"]],["θ","ə","t"],["θ","ə","t"])["candidates"][0]["kind"],"insertion")
    def test_different_errors(self):
        self.assertFalse(consensus([["θ","æ"]],["t","æ"],["θ","ɛ"])["candidates"])

if __name__=="__main__":unittest.main()
