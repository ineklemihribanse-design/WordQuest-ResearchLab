"""Research-only bridge from acoustic candidates to offline Turkish feedback.

Default registry is empty: no experiment has a production approval.
The registry must be supplied by a trusted application owner, not a model
response, learner input or a downloaded unsigned JSON file. Tests use fixtures.
"""
from dataclasses import dataclass, replace
import math
import unittest
import json
from lena_phoneme_coaching import coach, normalize, CUES

@dataclass(frozen=True)
class Evidence:
    model_id: str
    scope: str
    accent: str
    independent_turkish: bool
    approved: bool
    speakers: int
    accepted: int
    verified: int
    errors: int
    clean: int
    clean_alerts: int
    threshold: float

@dataclass(frozen=True)
class Candidate:
    model_id: str
    kind: str
    word_index: int
    score: float
    phone_index: int | None = None
    expected: str | None = None
    observed: str | None = None
    variant_excluded: bool = False

APPROVED_REGISTRY = ()

def probability(p):
    return type(p) in (float,int) and math.isfinite(p) and 0<=p<=1

def evidence_ok(e):
    if not isinstance(e,Evidence) or e.approved is not True or e.independent_turkish is not True:
        return False
    if e.scope not in ("substitution","word_retry") or e.accent not in ("US","UK"):
        return False
    nums=(e.speakers,e.accepted,e.verified,e.errors,e.clean,e.clean_alerts)
    if any(type(n) is not int or n<0 for n in nums):return False
    if e.speakers<30 or e.accepted<30 or e.errors<30 or e.clean<50:return False
    if e.verified>min(e.accepted,e.errors) or e.clean_alerts>min(e.clean,e.accepted-e.verified):return False
    p,r,f=(.95,.50,.01) if e.scope=="substitution" else (.80,.40,.05)
    return (probability(e.threshold) and e.verified/e.accepted>=p and
            e.verified/e.errors>=r and e.clean_alerts/e.clean<=f)

def abstain(reason):
    return dict(action="abstain",message=None,reason=reason,penalty=0)

def feedback(words, reference_phones, candidates, *, accent, audio_ok,
             reference_ok, retry_used=False, registry=APPROVED_REGISTRY):
    """reference_phones contains one explicit token list per reference word.
    Never derive phones from the candidate's word spelling.
    Registry provenance and audio/reference checks are upstream obligations.
    """
    if audio_ok is not True:
        return coach(dict(action="repeat_recording"))
    if retry_used is not False:return abstain("retry_budget")
    if accent not in ("US","UK") or reference_ok is not True:return abstain("reference_unavailable")
    if not isinstance(words,list) or not words or not all(isinstance(w,str) and w.strip() and len(w)<=100 and not any(ord(c)<32 for c in w) for w in words):
        return abstain("invalid_words")
    if not isinstance(reference_phones,list) or len(reference_phones)!=len(words) or any(not isinstance(p,list) or not p or any(not isinstance(q,str) or not q for q in p) for p in reference_phones):
        return abstain("invalid_reference_phones")
    if not isinstance(candidates,(list,tuple)) or not isinstance(registry,(list,tuple)):
        return abstain("invalid_candidates_or_registry")
    approvals={}
    for e in registry:
        if not evidence_ok(e):continue
        key=(e.model_id,e.scope,e.accent)
        if key in approvals:return abstain("ambiguous_registry")
        approvals[key]=e
    exact=[];retries=[]
    for c in candidates:
        if not isinstance(c,Candidate) or not isinstance(c.model_id,str) or c.kind not in ("substitution","word_retry"):continue
        if type(c.word_index) is not int or not 0<=c.word_index<len(words) or not probability(c.score):continue
        e=approvals.get((c.model_id,c.kind,accent))
        if e is None or c.score<e.threshold:continue
        if c.kind=="word_retry":
            retries.append(c);continue
        wi=c.word_index;pi=c.phone_index
        if type(pi) is not int or not 0<=pi<len(reference_phones[wi]):continue
        expected=normalize(c.expected);observed=normalize(c.observed)
        if expected!=normalize(reference_phones[wi][pi]) or expected not in CUES or observed not in CUES or expected==observed:continue
        if c.variant_excluded is not True:continue
        exact.append((c,expected,observed))
    keys={(c.word_index,c.phone_index,e,o) for c,e,o in exact}
    if len(keys)==1:
        c,e,o=max(exact,key=lambda item:item[0].score)
        result=coach(dict(action="specific_correction",word=words[c.word_index],
                          expected=e,observed=o,validated_upstream=True,acceptable_variant=False))
        if result["action"]=="specific_correction":
            return dict(result,word_index=c.word_index,phone_index=c.phone_index,accent=accent)
        # Accent-risk downgrade requires its own independently validated word policy.
    if retries:
        c=max(retries,key=lambda x:(x.score,-x.word_index))
        return dict(coach(dict(action="neutral_word_retry",word=words[c.word_index])),
                    word_index=c.word_index,accent=accent)
    return abstain("conflicting_candidates" if len(keys)>1 else "insufficient_validated_evidence")

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.words=["say","three","again"]
        self.ref=[["s","eɪ"],["θ","ɹ","i"],["ə","ɡ","ɛ","n"]]
        self.e=Evidence("fixture-model","substitution","US",True,True,40,100,96,120,100,1,.95)
        self.w=replace(self.e,scope="word_retry",threshold=.75)
        self.c=Candidate("fixture-model","substitution",1,.99,0,"θ","t",True)
        self.r=Candidate("fixture-model","word_retry",1,.9)
    def run_policy(self,cs=None,registry=None,**kwargs):
        return feedback(self.words,self.ref,[self.c] if cs is None else cs,
            accent=kwargs.get("accent","US"),audio_ok=kwargs.get("audio_ok",True),
            reference_ok=kwargs.get("reference_ok",True),retry_used=kwargs.get("retry_used",False),
            registry=[self.e,self.w] if registry is None else registry)
    def test_validated_coaching(self):
        q=self.run_policy();self.assertEqual(q["action"],"specific_correction")
        self.assertEqual(q["phone_index"],0);self.assertIn("kesintisiz",q["message"])
    def test_no_registry(self):
        self.assertEqual(feedback(self.words,self.ref,[self.c],accent="US",audio_ok=True,reference_ok=True)["action"],"abstain")
    def test_scope_not_reusable(self):
        self.assertEqual(self.run_policy(registry=[self.w])["action"],"abstain")
    def test_accent_not_reusable(self):
        self.assertEqual(self.run_policy(accent="UK")["action"],"abstain")
    def test_wrong_expected(self):
        self.assertEqual(self.run_policy([replace(self.c,expected="s")])["action"],"abstain")
    def test_phone_index(self):
        self.assertEqual(self.run_policy([replace(self.c,phone_index=99)])["action"],"abstain")
    def test_variant_unknown(self):
        self.assertEqual(self.run_policy([replace(self.c,variant_excluded=False)])["action"],"abstain")
    def test_unapproved(self):
        self.assertEqual(self.run_policy(registry=[replace(self.e,approved=False)])["action"],"abstain")
    def test_score_nan(self):
        self.assertEqual(self.run_policy([replace(self.c,score=float("nan"))])["action"],"abstain")
    def test_calibrated_threshold(self):
        self.assertEqual(self.run_policy([replace(self.c,score=.94)])["action"],"abstain")
    def test_conflict(self):
        self.assertEqual(self.run_policy([self.c,replace(self.c,observed="s")])["action"],"abstain")
    def test_conflict_retry(self):
        q=self.run_policy([self.c,replace(self.c,observed="s"),self.r])
        self.assertEqual(q["action"],"neutral_word_retry");self.assertNotIn("observed",q)
    def test_budget(self):
        self.assertEqual(self.run_policy(retry_used=True)["action"],"abstain")
    def test_audio(self):
        self.assertEqual(self.run_policy(audio_ok=False)["action"],"repeat_recording")
    def test_duplicate_registry(self):
        self.assertEqual(self.run_policy(registry=[self.e,self.e])["action"],"abstain")
    def test_wrong_model(self):
        self.assertEqual(self.run_policy([replace(self.c,model_id="another")])["action"],"abstain")
    def test_independent_data_required(self):
        self.assertEqual(self.run_policy(registry=[replace(self.e,independent_turkish=False)])["action"],"abstain")
    def test_variant_risk_not_promoted(self):
        self.words=["go"];self.ref=[["ɡ","oʊ"]]
        c=replace(self.c,word_index=0,phone_index=1,expected="oʊ",observed="əʊ")
        self.assertEqual(self.run_policy([c])["action"],"abstain")
    def test_no_reference(self):
        self.assertEqual(self.run_policy(reference_ok=False)["action"],"abstain")

if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PipelineTests))
    print("LENA_PIPELINE",json.dumps(dict(tests=result.testsRun,passed=result.wasSuccessful(),
          default_approved_models=len(APPROVED_REGISTRY),acoustic_accuracy_measured=False,release_approved=False)),flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
