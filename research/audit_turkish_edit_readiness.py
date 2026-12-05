"""Offline, aggregate-only readiness audit for natural edit evaluation.
Run after the existing manifest validator. No recordings or row-level labels
are uploaded. A usable test set must support EACH error type, not just total
recordings. Readiness is not model accuracy or permission verification.
"""
import argparse, collections, json, pathlib, unittest
from validate_private_phoneme_manifest import validate, edits

KINDS=("substitution","deletion","insertion")
TR={"turkish","türkçe","turkce"}

def readiness(rows):
    counts={split:collections.Counter() for split in ("train","validation","test")}
    speakers={split:collections.defaultdict(set) for split in counts}
    for r in rows:
        if r["self_reported_l1"].strip().casefold() not in TR:continue
        if r["quality_status"]!="usable" or r["adjudication_status"] not in ("agreed","adjudicated"):continue
        split=r["split"];c=counts[split];s=speakers[split];sp=r["speaker_id"]
        c["eligible"]+=1;s["eligible"].add(sp)
        if r["acceptable_variant"]:
            c["acceptable_variants"]+=1;s["acceptable_variants"].add(sp);continue
        d,mandatory,possible=edits(r["reference_phones"],r["actual_phone_sequence"])
        if mandatory!=possible or len(mandatory)!=d:
            c["ambiguous"]+=1;continue
        if not d:c["clean"]+=1;s["clean"].add(sp)
        for kind in KINDS:
            n=sum(e[0]==kind for e in mandatory)
            c[kind]+=n
            if n:s[kind].add(sp)
        if d>=2:c["multi_error_records"]+=1;s["multi_error_records"].add(sp)
    report={}
    # Development partitions and held-out test must all be represented.
    for split,c in counts.items():
        s=speakers[split];threshold=30 if split=="test" else 20
        min_speakers=20 if split=="test" else 10
        groups={k:dict(events=c[k],speakers=len(s[k]),
                  ready=c[k]>=threshold and len(s[k])>=min_speakers) for k in KINDS}
        clean_ready=c["clean"]>=50 and len(s["clean"])>=min_speakers
        report[split]=dict(eligible=c["eligible"],speakers=len(s["eligible"]),
            ambiguous=c["ambiguous"],clean=c["clean"],clean_speakers=len(s["clean"]),
            acceptable_variants=c["acceptable_variants"],multi_error_records=c["multi_error_records"],
            by_kind=groups,clean_ready=clean_ready,
            ready=clean_ready and all(g["ready"] for g in groups.values()))
    return dict(aggregate_only=True,release_approved=False,partitions=report,
        all_edit_types_ready=all(v["ready"] for v in report.values()),
        limitation="Intake support only; real independent speaker provenance, consent, recording quality and expert annotation must be verified. No synthetic errors or acceptable dialect variants count as natural errors.")

class Tests(unittest.TestCase):
    def test_empty(self):self.assertFalse(readiness([])["all_edit_types_ready"])
    def test_classes(self):
        base=dict(self_reported_l1="Turkish",quality_status="usable",adjudication_status="agreed",
            split="test",speaker_id="fixture",acceptable_variant=False)
        rows=[dict(base,reference_phones=["s","k"],actual_phone_sequence=["k"]),
            dict(base,reference_phones=["f","l"],actual_phone_sequence=["f","ɪ","l"]),
            dict(base,reference_phones=["θ"],actual_phone_sequence=["t"]),
            dict(base,reference_phones=["t","t"],actual_phone_sequence=["t"]),
            dict(base,reference_phones=["θ"],actual_phone_sequence=["t"],acceptable_variant=True)]
        r=readiness(rows)["partitions"]["test"]
        self.assertEqual(r["by_kind"]["deletion"]["events"],1)
        self.assertEqual(r["by_kind"]["insertion"]["events"],1)
        self.assertEqual(r["by_kind"]["substitution"]["events"],1)
        self.assertEqual(r["ambiguous"],1);self.assertFalse(r["ready"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    for name in ("manifest","audio-root","report"):p.add_argument("--"+name,type=pathlib.Path)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        raise SystemExit(0 if r.wasSuccessful() else 1)
    if not all((a.manifest,a.audio_root,a.report)):p.error("private offline inputs required")
    try:
        rows=[json.loads(l) for l in a.manifest.read_text().splitlines() if l.strip()]
        validate(rows,a.audio_root)
        a.report.write_text(json.dumps(readiness(rows),indent=2))
    except Exception:
        raise SystemExit("Private intake rejected; no personal data logged.")
