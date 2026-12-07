"""Non-regression gate for SpeechLab research candidates.

Select one candidate on calibration only. Development may veto, never
select a different candidate. This is NOT a release/clinical accuracy claim.
Compare identical labelled positions, and preserve every existing exact hit.
An abstention is not a correct diagnosis. Insertions use separate gap metrics.
"""
from collections import Counter
from math import isfinite
import unittest

ABSTAIN = "<abstain>"
KINDS = {"clean", "substitution", "deletion", "insertion"}

def _index(rows):
    result={}
    for r in rows:
        key=r["id"]
        if key in result: raise ValueError("duplicate position")
        kind=r["kind"]
        if kind not in KINDS: raise ValueError("invalid kind")
        if not isinstance(r["speaker"],str) or not r["speaker"]: raise ValueError("missing speaker")
        if r["expected"]==ABSTAIN or r["observed"]==ABSTAIN: raise ValueError("invalid gold")
        expected,observed=r["expected"],r["observed"]
        if kind=="clean" and (expected is None or expected!=observed): raise ValueError("invalid clean")
        if kind=="substitution" and (expected is None or observed is None or expected==observed): raise ValueError("invalid substitution")
        if kind=="deletion" and (expected is None or observed is not None): raise ValueError("invalid deletion")
        if kind=="insertion" and (expected is not None or observed is None): raise ValueError("invalid insertion")
        result[key]=r
    if not result: raise ValueError("empty cohort")
    return result

def alert(r):
    return r["prediction"]!=ABSTAIN and r["prediction"]!=r["expected"]

def exact(r):
    return alert(r) and r["kind"]!="clean" and r["prediction"]==r["observed"]

def compare(baseline,candidate):
    b,c=_index(baseline),_index(candidate)
    if b.keys()!=c.keys(): raise ValueError("cohort mismatch")
    if any(any(b[k][x]!=c[k][x] for x in ("speaker","kind","expected","observed")) for k in b):
        raise ValueError("gold mismatch")
    def measure(rs):
        counts=Counter();speakers=set()
        for r in rs.values():
            kind=r["kind"];counts[kind]+=1
            if r["prediction"]!=ABSTAIN:counts["covered"]+=1
            if alert(r):counts["alerts"]+=1;counts["false_clean"]+=int(kind=="clean")
            if exact(r):counts["true"]+=1;counts["true_"+kind]+=1;speakers.add(r["speaker"])
        errors=sum(counts[k] for k in KINDS-{"clean"})
        return dict(n=len(rs),errors=errors,clean=counts["clean"],alerts=counts["alerts"],true=counts["true"],
                    precision=counts["true"]/counts["alerts"] if counts["alerts"] else None,
                    recall=counts["true"]/errors if errors else None,
                    clean_false_rate=counts["false_clean"]/counts["clean"] if counts["clean"] else None,
                    false_clean=counts["false_clean"],covered=counts["covered"],true_speakers=len(speakers),
                    by_kind={k:{"gold":counts[k],"true":counts["true_"+k]} for k in KINDS-{"clean"}})
    old,new=measure(b),measure(c)
    lost=sum(exact(b[k]) and not exact(c[k]) for k in b)
    gained=sum(exact(c[k]) and not exact(b[k]) for k in b)
    reasons=[]
    if new["precision"] is None or old["precision"] is None or new["precision"]<max(.90,old["precision"]):reasons.append("precision")
    if new["clean_false_rate"] is None or old["clean_false_rate"] is None or new["clean_false_rate"]>min(.01,old["clean_false_rate"]):reasons.append("clean_false_rate")
    if new["clean"]<50 or new["true"]<10 or new["true_speakers"]<3:reasons.append("sample_support")
    if lost:reasons.append("existing_correct_alerts_lost")
    if new["covered"]<old["covered"]:reasons.append("coverage_regression")
    if gained<1:reasons.append("no_recall_gain")
    return dict(passed=not reasons,reasons=reasons,baseline=old,candidate=new,lost=lost,gained=gained)

def select(calibration,development):
    """Input split: {'baseline': [rows], 'candidates': {name: [rows]}}."""
    cal_speakers={r["speaker"] for r in calibration["baseline"]}
    dev_speakers={r["speaker"] for r in development["baseline"]}
    if cal_speakers&dev_speakers:raise ValueError("speaker leakage")
    reports={k:compare(calibration["baseline"],v) for k,v in calibration["candidates"].items()}
    eligible=[k for k,v in reports.items() if v["passed"]]
    if not eligible:return dict(selected=None,passed=False,calibration=reports,development=None,release_approved=False)
    chosen=max(sorted(eligible),key=lambda k:(reports[k]["gained"],reports[k]["candidate"]["precision"]))
    dev=compare(development["baseline"],development["candidates"][chosen])
    return dict(selected=chosen,passed=dev["passed"],calibration=reports,development=dev,release_approved=False)

class Tests(unittest.TestCase):
    def fixture(self,prefix="s"):
        b=[]
        for i in range(100):
            b.append(dict(id=f"c{i}",speaker=prefix+str(i%3),kind="clean",expected="t",observed="t",prediction="t"))
        for i in range(12):
            b.append(dict(id=f"e{i}",speaker=prefix+str(i%3),kind="substitution",expected="t",observed="θ",prediction="θ" if i<10 else "t"))
        return b
    def improved(self,b):
        return [dict(r,prediction="θ") if r["id"]=="e10" else dict(r) for r in b]
    def test_gain(self):
        b=self.fixture();r=compare(b,self.improved(b));self.assertTrue(r["passed"]);self.assertEqual(r["gained"],1)
    def test_loss(self):
        b=self.fixture();c=self.improved(b);c[-12]["prediction"]=ABSTAIN
        self.assertIn("existing_correct_alerts_lost",compare(b,c)["reasons"])
    def test_false_alert(self):
        b=self.fixture();c=self.improved(b);c[0]["prediction"]="d"
        self.assertIn("clean_false_rate",compare(b,c)["reasons"])
    def test_no_gain(self):
        b=self.fixture();self.assertIn("no_recall_gain",compare(b,b)["reasons"])
    def test_coverage(self):
        b=self.fixture();c=self.improved(b);c[0]["prediction"]=ABSTAIN
        self.assertIn("coverage_regression",compare(b,c)["reasons"])
    def test_cohort(self):
        b=self.fixture()
        with self.assertRaises(ValueError):compare(b,b[:-1])
    def test_gold(self):
        b=self.fixture();c=self.improved(b);c[0]["speaker"]="other"
        with self.assertRaises(ValueError):compare(b,c)
    def test_leakage(self):
        b=self.fixture();split={"baseline":b,"candidates":{"new":self.improved(b)}}
        with self.assertRaises(ValueError):select(split,split)
    def test_veto_no_reselect(self):
        b=self.fixture("cal");d=self.fixture("dev")
        out=select({"baseline":b,"candidates":{"new":self.improved(b)}},{"baseline":d,"candidates":{"new":d}})
        self.assertEqual(out["selected"],"new");self.assertFalse(out["passed"])
    def test_edit_types(self):
        b=self.fixture()
        b.extend([dict(id="del",speaker="s0",kind="deletion",expected="t",observed=None,prediction="t"),dict(id="ins",speaker="s1",kind="insertion",expected=None,observed="p",prediction=None)])
        c=[dict(r) for r in b];c[-2]["prediction"]=None;c[-1]["prediction"]="p"
        q=compare(b,c);self.assertTrue(q["passed"]);self.assertEqual(q["candidate"]["by_kind"]["deletion"]["true"],1);self.assertEqual(q["candidate"]["by_kind"]["insertion"]["true"],1)

if __name__=="__main__":
    unittest.main()
