"""SpeechData V0.5: isolate teacher demonstrations from natural learner errors.
A model prediction cannot establish the recording's origin. Private reviewer
metadata is required, and held-out demonstration clips are never relabeled as
training clips. Only aggregate counts are public.
"""
import argparse, collections, json, pathlib, sys, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from source_registry import require, valid_id
from validate_private_phoneme_manifest import validate, edits
ORIGINS={"natural_learner","correct_demonstration","deliberate_error","synthetic","unknown"}
def partition(rows,origin_rows):
    by={}
    for o in origin_rows:
        h=o.get("sha256");require(isinstance(h,str) and h not in by,"invalid or duplicate provenance")
        require(o.get("origin") in ORIGINS,"invalid origin")
        require(valid_id(o.get("reviewer_id")) and valid_id(o.get("evidence_id")),"documented human review required")
        require(o.get("reviewed") is True,"unreviewed provenance")
        by[h]=o
    require(len(rows)==len({r["sha256"] for r in rows}),"duplicate recording")
    require(set(by)=={r["sha256"] for r in rows},"every record needs explicit provenance")
    natural=[];auxiliary=[];excluded=collections.Counter();counts=collections.Counter()
    for r in rows:
        o=by[r["sha256"]]["origin"];counts[o]+=1
        if r["quality_status"]!="usable" or r["adjudication_status"] not in ("agreed","adjudicated"):
            excluded["unusable_or_uncertain"]+=1;continue
        if r["acceptable_variant"]:
            excluded["acceptable_variant"]+=1;continue
        d,c,p=edits(r["reference_phones"],r["actual_phone_sequence"])
        if o=="natural_learner":
            natural.append(r)
        elif o in ("correct_demonstration","deliberate_error"):
            if (o=="correct_demonstration" and d!=0) or (o=="deliberate_error" and d==0):
                excluded["origin_label_conflict"]+=1;continue
            if r["split"]!="train":
                excluded["demonstration_holdout_not_reassigned"]+=1;continue
            auxiliary.append(r)
        else:excluded["synthetic_or_unknown"]+=1
    require(not({r["speaker_id"] for r in auxiliary}&{r["speaker_id"] for r in natural if r["split"]!="train"}),"auxiliary speaker overlaps holdout")
    return natural,auxiliary,dict(origin_counts=dict(counts),natural_partitions=dict(collections.Counter(r["split"] for r in natural)),auxiliary_train=len(auxiliary),excluded=dict(excluded),aggregate_only=True,release_approved=False)
class Tests(unittest.TestCase):
    def test_roles(self):
        def row(k,split,actual):
            return dict(sha256=k,speaker_id=k,split=split,quality_status="usable",adjudication_status="agreed",acceptable_variant=False,reference_phones=["θ"],actual_phone_sequence=[actual])
        rows=[row("a","train","θ"),row("b","train","t"),row("c","test","t"),row("d","test","t"),row("e","train","θ"),row("f","train","t")]
        origins=[dict(sha256=r["sha256"],origin=o,reviewer_id="human",evidence_id="fixture",reviewed=True) for r,o in zip(rows,["correct_demonstration","deliberate_error","natural_learner","deliberate_error","deliberate_error","unknown"])]
        n,a,q=partition(rows,origins)
        self.assertEqual([r["sha256"] for r in n],["c"])
        self.assertEqual([r["sha256"] for r in a],["a","b"])
        self.assertEqual(q["excluded"]["origin_label_conflict"],1)
        self.assertEqual(q["excluded"]["demonstration_holdout_not_reassigned"],1)
        self.assertFalse(q["release_approved"])
        with self.assertRaises(ValueError):partition(rows,origins[:-1])
        with self.assertRaises(ValueError):partition(rows,[dict(origins[0],reviewed=False)]+origins[1:])
        with self.assertRaises(ValueError):partition([dict(rows[0],speaker_id="c")]+rows[1:],origins)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    for k in ("manifest","origins","audio-root","natural-output","auxiliary-output","report"):p.add_argument("--"+k,type=pathlib.Path)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not all((a.manifest,a.origins,a.audio_root,a.natural_output,a.auxiliary_output,a.report)):p.error("private inputs required")
    try:
        read=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        rows=read(a.manifest);validate(rows,a.audio_root)
        natural,auxiliary,report=partition(rows,read(a.origins))
        for path,items in ((a.natural_output,natural),(a.auxiliary_output,auxiliary)):
            with path.open("x",encoding="utf8") as f:
                for r in items:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        with a.report.open("x",encoding="utf8") as f:json.dump(report,f,indent=2)
    except Exception:raise SystemExit("Private provenance partition rejected; no private details logged.")
