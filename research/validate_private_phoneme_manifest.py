"""Private, offline learner-corpus intake. Never upload recordings or manifests to CI.
Only aggregate counts are written; synthetic fixtures test software, not accuracy.
Input JSONL follows the documented schema. Labels are adjudicated human transcriptions.
"""
import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import tempfile
import unittest
import wave

SCHEMA = "wq-phoneme-intake-v1"
SPLITS = {"train", "validation", "test"}
REQUIRED = {"schema", "speaker_id", "consent_record_id", "adult_confirmed",
            "self_reported_l1", "research_permission", "commercial_training_permission",
            "split", "session_id", "prompt_id", "audio_path", "sha256", "sample_rate",
            "reference_phones", "actual_phone_sequence", "annotator_1", "annotator_2",
            "adjudication_status", "acceptable_variant", "quality_status"}
ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

class IntakeError(ValueError):
    pass

def need(condition, message):
    if not condition:
        raise IntakeError(message)

def phone_list(value):
    return isinstance(value, list) and 0 < len(value) <= 160 and all(
        isinstance(p, str) and 0 < len(p) <= 24 and not any(c.isspace() for c in p)
        for p in value
    )

def edits(reference, actual):
    """Compute all optimal unit-cost alignments compactly.
    Return the edit events present in every optimal path and in any path.
    Event: (kind, reference index/gap, expected, observed).
    Never assign an exact location to ambiguous repeated-phone edits.
    """
    n, m = len(reference), len(actual)
    dp = [[None]*(m+1) for _ in range(n+1)]
    dp[0][0] = (0, frozenset(), frozenset())
    for i in range(n+1):
        for j in range(m+1):
            if not (i or j):
                continue
            candidates = []
            def add(ii, jj, event):
                cost, mandatory, possible = dp[ii][jj]
                events = frozenset([event]) if event else frozenset()
                candidates.append((cost+bool(event), mandatory|events, possible|events))
            if i and j:
                event = None if reference[i-1] == actual[j-1] else (
                    "substitution", i-1, reference[i-1], actual[j-1])
                add(i-1, j-1, event)
            if i:
                add(i-1, j, ("deletion", i-1, reference[i-1], ""))
            if j:
                add(i, j-1, ("insertion", i, "", actual[j-1]))
            best = min(c[0] for c in candidates)
            opts = [c for c in candidates if c[0] == best]
            mandatory, possible = opts[0][1], opts[0][2]
            for _, a, b in opts[1:]:
                mandatory = mandatory & a
                possible = possible | b
            dp[i][j] = (best, mandatory, possible)
    return dp[n][m]

def validate(rows, root):
    root = pathlib.Path(root).resolve(strict=True)
    need(root.is_dir(), "audio root is not a directory")
    scope_counts = collections.Counter()
    speakers = {}
    sessions = {}
    hashes = set()
    paths = set()
    counts = collections.defaultdict(collections.Counter)
    pair_counts = collections.defaultdict(collections.Counter)
    seen_speakers = collections.defaultdict(set)
    tr_speakers = collections.defaultdict(set)
    eligible_tr_speakers = collections.defaultdict(set)
    pair_speakers = collections.defaultdict(lambda: collections.defaultdict(set))
    for row in rows:
        need(isinstance(row, dict) and REQUIRED <= row.keys(), "missing required fields")
        need(row["schema"] == SCHEMA, "unsupported schema")
        for field in ("speaker_id", "consent_record_id", "session_id", "prompt_id", "annotator_1", "annotator_2"):
            need(isinstance(row[field], str) and ID.fullmatch(row[field]), "invalid identifier")
        need(row["adult_confirmed"] is True and row["research_permission"] is True
             and type(row["commercial_training_permission"]) is bool, "missing adult or documented use permission")
        scope=row.get("use_scope","commercial_allowed")
        need(scope in ("personal_research_only","commercial_allowed"),"invalid use scope")
        need(scope=="personal_research_only" or row["commercial_training_permission"] is True,"commercial permission missing")
        need(isinstance(row["self_reported_l1"], str) and row["self_reported_l1"].strip(), "missing self-reported L1")
        need(row["annotator_1"] != row["annotator_2"], "independent annotation required")
        split = row["split"]
        need(isinstance(split, str) and split in SPLITS, "unknown split")
        speaker = row["speaker_id"]
        need(speakers.setdefault(speaker, split) == split, "speaker leakage across partitions")
        session = (speaker, row["session_id"])
        need(sessions.setdefault(session, split) == split, "session leakage")
        need(row["adjudication_status"] in ("agreed", "adjudicated", "uncertain"), "invalid adjudication state")
        need(type(row["acceptable_variant"]) is bool, "variant decision must be explicit")
        need(row["quality_status"] in ("usable", "unusable", "uncertain"), "invalid recording quality state")
        need(phone_list(row["reference_phones"]) and phone_list(row["actual_phone_sequence"]), "invalid tokenized phonemes")
        need(isinstance(row["audio_path"], str), "invalid audio path")
        rel = pathlib.Path(row["audio_path"])
        need(not rel.is_absolute() and ".." not in rel.parts, "audio path must be private and relative")
        audio = (root/rel).resolve(strict=True)
        need(audio.is_relative_to(root) and audio.is_file(), "audio escapes private root")
        need(audio not in paths, "duplicate audio path")
        paths.add(audio)
        need(isinstance(row["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]), "invalid hash")
        h = hashlib.sha256()
        with audio.open("rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                h.update(chunk)
        digest = h.hexdigest()
        need(digest == row["sha256"] and digest not in hashes, "audio hash mismatch or duplicate audio")
        hashes.add(digest)
        with wave.open(str(audio), "rb") as f:
            rate = f.getframerate()
            need(type(row["sample_rate"]) is int and rate == row["sample_rate"] and rate in (16000, 44100, 48000), "sample rate mismatch")
            need(f.getnchannels() == 1 and f.getsampwidth() == 2, "expected mono PCM16 WAV")
            need(.2 <= f.getnframes()/rate <= 30, "audio duration outside supported range")
        scope_counts[scope]+=1
        c = counts[split]
        c["recordings"] += 1
        seen_speakers[split].add(speaker)
        is_tr = row["self_reported_l1"].strip().casefold() in {"turkish", "türkçe", "turkce"}
        if is_tr:
            tr_speakers[split].add(speaker)
            c["turkish_recordings"] += 1
        if row["quality_status"] != "usable" or row["adjudication_status"] == "uncertain":
            c["excluded_uncertain"] += 1
            continue
        if row["acceptable_variant"]:
            c["acceptable_variant"] += 1
            continue  # Do not treat acceptable dialect differences as errors.
        dist, certain, possible = edits(row["reference_phones"], row["actual_phone_sequence"])
        c["eligible_recordings"] += 1
        if is_tr:
            eligible_tr_speakers[split].add(speaker)
            c["eligible_turkish_recordings"] += 1
        c["clean_recordings" if dist == 0 else "error_recordings"] += 1
        c["ambiguous_recordings"] += int(certain != possible)
        for kind, _, expected, observed in certain:
            c[kind] += 1
            if kind == "substitution":
                pair_counts[split][expected+"→"+observed] += 1
                pair_speakers[split][expected+"→"+observed].add(speaker)
    # Small-cell suppression avoids exporting rare individual examples.
    report = {}
    for split in sorted(SPLITS):
        c = counts[split]
        report[split] = dict(c, speakers=len(seen_speakers[split]), turkish_speakers=len(tr_speakers[split]), eligible_turkish_speakers=len(eligible_tr_speakers[split]))
        report[split]["substitution_pairs_at_least_10_events"] = {
            k:v for k,v in sorted(pair_counts[split].items()) if v>=10 and len(pair_speakers[split][k])>=5
        }
    return dict(schema=SCHEMA, aggregate_only=True, release_approved=False,
                partitions=report, use_scope_counts=dict(scope_counts), personal_research_only=bool(scope_counts["personal_research_only"]), independent_turkish_test_ready=(
                    len(eligible_tr_speakers["test"])>=30 and counts["test"]["eligible_turkish_recordings"]>=100),
                limitation="Readiness is an intake count, not verified acoustic performance. Consent IDs are assertions; verify documents separately. No raw audio, identifiers, paths or individual phone sequences in report.")

def distance(reference, actual):
    """Unit edit distance without choosing a preferred optimal alignment."""
    prev = list(range(len(actual)+1))
    for i, p in enumerate(reference, 1):
        cur = [i]
        for j, q in enumerate(actual, 1):
            cur.append(min(prev[j]+1, cur[-1]+1, prev[j-1]+int(p!=q)))
        prev = cur
    return prev[-1]

def evaluate_predictions(rows, predictions):
    """Offline, strict test-only comparison after validate() has succeeded.
    Predictions are private JSONL records: sha256, status (decoded/abstain),
    predicted_phones. The complete eligible test cohort must be supplied.
    This compares inferred edits, not the real UI's calibrated decisions.
    No tuning, no per-record exports, no automatic approval.
    """
    cohort = {r["sha256"]:r for r in rows if r["split"]=="test"
              and r["quality_status"]=="usable"
              and r["adjudication_status"] in ("agreed","adjudicated")}
    need(bool(cohort), "no adjudicated usable test records")
    by_hash = {}
    for pred in predictions:
        need(isinstance(pred,dict) and isinstance(pred.get("sha256"),str), "invalid prediction")
        key=pred["sha256"]
        need(key in cohort and key not in by_hash, "prediction outside test cohort or duplicate")
        status=pred.get("status"); sequence=pred.get("predicted_phones")
        need(status in ("decoded","abstain"), "explicit prediction status required")
        need((status=="abstain" and sequence is None) or
             (status=="decoded" and (sequence==[] or phone_list(sequence))), "invalid predicted phone sequence")
        by_hash[key]=pred
    need(set(by_hash)==set(cohort), "missing test predictions; explicitly mark abstention")
    kinds=("substitution","deletion","insertion")
    totals=collections.defaultdict(collections.Counter)
    speakers=collections.defaultdict(set)
    per_speaker=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    def add(c, r, pred):
        c["eligible"]+=1
        decoded=pred["status"]=="decoded";actual=r["actual_phone_sequence"];ref=r["reference_phones"]
        c["decoded"]+=int(decoded);c["abstained"]+=int(not decoded)
        c["spoken_phones_all"]+=len(actual)
        if decoded:
            seq=pred["predicted_phones"]
            c["spoken_phones_decoded"]+=len(actual)
            c["phone_edits"]+=distance(actual,seq)
            c["exact_spoken_sequences"]+=int(actual==seq)
        if r["acceptable_variant"]:
            c["acceptable_variants_excluded_from_diagnosis"]+=1
            return
        d,gold,possible=edits(ref,actual)
        # Multiplicity cannot be recovered from set-valued events; ambiguous
        # repeated edits are excluded from strict localization, not invented.
        if gold!=possible or len(gold)!=d:
            c["ambiguous_gold_excluded"]+=1
            return
        c["strict_evaluable"]+=1
        c["clean_records"]+=int(d==0)
        c["error_records"]+=int(d>0)
        for kind in kinds:c[kind+"_gold"]+=sum(e[0]==kind for e in gold)
        if not decoded:return
        pd,claimed,may=edits(ref,seq)
        if claimed!=may or len(claimed)!=pd:
            c["ambiguous_prediction_records"]+=1
        # Only edits present in every optimal alignment are exact claims.
        c["exact_claim_records"]+=int(bool(claimed))
        c["clean_claim_records"]+=int(d==0 and bool(claimed))
        c["clean_sequence_mismatch_records"]+=int(d==0 and pd>0)
        for kind in kinds:
            a={e for e in claimed if e[0]==kind};b={e for e in gold if e[0]==kind}
            c[kind+"_claims"]+=len(a)
            c[kind+"_true"]+=len(a&b)
    for key,r in cohort.items():
        is_tr=r["self_reported_l1"].strip().casefold() in {"turkish","türkçe","turkce"}
        for scope in ("all","turkish") if is_tr else ("all",):
            speakers[scope].add(r["speaker_id"])
            add(totals[scope],r,by_hash[key])
            add(per_speaker[scope][r["speaker_id"]],r,by_hash[key])
    def ratio(n,d):return n/d if d else None
    def summary(c):
        report=dict(c,coverage=ratio(c["decoded"],c["eligible"]),
            decoded_phone_error_rate=ratio(c["phone_edits"],c["spoken_phones_decoded"]),
            clean_exact_claim_rate=ratio(c["clean_claim_records"],c["clean_records"]),
            clean_sequence_mismatch_rate=ratio(c["clean_sequence_mismatch_records"],c["clean_records"]))
        for kind in kinds:
            report[kind]=dict(gold=c[kind+"_gold"],claims=c[kind+"_claims"],true=c[kind+"_true"],
                precision=ratio(c[kind+"_true"],c[kind+"_claims"]),
                recall=ratio(c[kind+"_true"],c[kind+"_gold"]))
        return report
    import random
    def cluster_ci(group):
        # Descriptive 95% speaker-cluster bootstrap; no release guarantee.
        rows=list(group.values())
        if len(rows)<5:return None
        rng=random.Random(762);recalls=[];precisions=[]
        for _ in range(1000):
            c=collections.Counter()
            for __ in rows:c.update(rng.choice(rows))
            gold=sum(c[k+"_gold"] for k in kinds)
            claims=sum(c[k+"_claims"] for k in kinds)
            true=sum(c[k+"_true"] for k in kinds)
            if gold:recalls.append(true/gold)
            if claims:precisions.append(true/claims)
        def interval(v):
            if not v:return None
            v.sort();return [v[int(.025*(len(v)-1))],v[int(.975*(len(v)-1))]]
        return dict(exact_edit_recall=interval(recalls),exact_edit_precision=interval(precisions))
    return dict(aggregate_only=True,experimental=True,release_approved=False,
                scopes={k:dict(summary(totals[k]),speakers=len(speakers[k]),
                               speaker_cluster_intervals=cluster_ci(per_speaker[k]))
                        for k in ("all","turkish")},
                limitation="Decoded PER is conditional on coverage. Ambiguous gold excluded from exact localization; abstentions remain in gold recall denominator. Predicted sequence edits are not actual calibrated UI claims. Acceptable variants excluded from diagnosis. Test data must remain untouched by training and threshold selection. No independent provenance established by this script alone.")

class Tests(unittest.TestCase):
    def test_substitution(self):
        self.assertEqual(edits(["θ","r","i"],["t","r","i"])[1],{("substitution",0,"θ","t")})
    def test_insertion(self):
        self.assertEqual(edits(["f","l","m"],["f","ɪ","l","m"])[1],{("insertion",1,"","ɪ")})
    def test_deletion(self):
        self.assertEqual(edits(["s","k","u","l"],["k","u","l"])[1],{("deletion",0,"s","")})
    def test_repeated_ambiguous(self):
        cost,certain,possible=edits(["t","t"],["t"])
        self.assertEqual(cost,1);self.assertFalse(certain);self.assertEqual(len(possible),2)
    def test_clean(self):
        self.assertEqual(edits(["i"],["i"]),(0,frozenset(),frozenset()))
    def test_offline_evaluation(self):
        def row(k,ref,actual,**extra):
            return dict(sha256=k,split="test",quality_status="usable",adjudication_status="agreed",
                        acceptable_variant=False,reference_phones=ref,actual_phone_sequence=actual,
                        self_reported_l1="Turkish",speaker_id="synthetic"+k,**extra)
        a=row("a",["θ","r","i"],["t","r","i"])
        b=row("b",["s","k"],["k"])
        c=row("c",["f","l"],["f","ɪ","l"])
        d=row("d",["t","t"],["t"])
        e=row("e",["i"],["i"])
        f=row("f",["r"],["r"]);f["acceptable_variant"]=True
        rows=[a,b,c,d,e,f]
        preds=[dict(sha256=k,status="decoded",predicted_phones=seq)
               for k,seq in (("a",["t","r","i"]),("c",["f","ɪ","l"]),("d",["t"]),("e",["ɪ"]),("f",["l"]))]
        preds.append(dict(sha256="b",status="abstain",predicted_phones=None))
        report=evaluate_predictions(rows,preds);q=report["scopes"]["turkish"]
        self.assertEqual(q["decoded"],5);self.assertEqual(q["abstained"],1)
        self.assertEqual(q["substitution"]["true"],1);self.assertEqual(q["substitution"]["claims"],2)
        self.assertEqual(q["deletion"]["recall"],0);self.assertEqual(q["insertion"]["recall"],1)
        self.assertEqual(q["ambiguous_gold_excluded"],1);self.assertEqual(q["clean_claim_records"],1)
        self.assertEqual(q["acceptable_variants_excluded_from_diagnosis"],1)
        self.assertFalse(report["release_approved"])
        with self.assertRaises(IntakeError):evaluate_predictions(rows,preds[:-1])
        with self.assertRaises(IntakeError):evaluate_predictions(rows,preds+[preds[0]])
        with self.assertRaises(IntakeError):evaluate_predictions(rows,preds+[dict(sha256="outside",status="abstain",predicted_phones=None)])
    def test_intake(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)
            def make(name,speaker,split,amplitude):
                file=root/(name+".wav")
                with wave.open(str(file),"wb") as f:
                    f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000)
                    f.writeframes(amplitude.to_bytes(2,"little",signed=True)*4000)
                return dict(schema=SCHEMA,speaker_id=speaker,consent_record_id="fixture",
                    adult_confirmed=True,self_reported_l1="Turkish",research_permission=True,
                    commercial_training_permission=True,split=split,session_id="session",
                    prompt_id="fixture",audio_path=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    sample_rate=16000,reference_phones=["θ","r","i"],actual_phone_sequence=["t","r","i"],
                    annotator_1="a",annotator_2="b",adjudication_status="agreed",
                    acceptable_variant=False,quality_status="usable")
            a=make("a","speaker1","train",1);b=make("b","speaker2","test",2)
            r=validate([a,b],root)
            self.assertEqual(r["partitions"]["test"]["substitution"],1)
            self.assertFalse(r["independent_turkish_test_ready"])
            self.assertNotIn("speaker1",json.dumps(r))
            with self.assertRaises(IntakeError):validate([a,dict(b,speaker_id="speaker1")],root)
            with self.assertRaises(IntakeError):validate([a,a],root)
            with self.assertRaises(IntakeError):validate([dict(a,commercial_training_permission=False)],root)
            personal=dict(a,use_scope="personal_research_only",commercial_training_permission=False)
            self.assertTrue(validate([personal],root)["personal_research_only"])
            with self.assertRaises(IntakeError):validate([dict(personal,research_permission=False)],root)
            with self.assertRaises(IntakeError):validate([dict(a,annotator_2="a")],root)
            with self.assertRaises(IntakeError):validate([dict(a,sha256="0"*64)],root)
            with self.assertRaises(IntakeError):validate([dict(a,audio_path="../outside.wav")],root)
            r=validate([dict(a,acceptable_variant=True)],root)
            self.assertEqual(r["partitions"]["train"].get("substitution",0),0)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--manifest",type=pathlib.Path)
    p.add_argument("--audio-root",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    p.add_argument("--predictions",type=pathlib.Path,help="optional private test prediction JSONL")
    a=p.parse_args()
    if a.self_test:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if not all((a.manifest,a.audio_root,a.report)):
        p.error("private manifest, audio root and report are required")
    try:
        with a.manifest.open(encoding="utf-8") as f:
            rows=[json.loads(line) for line in f if line.strip()]
        report=validate(rows,a.audio_root)
        if a.predictions:
            with a.predictions.open(encoding="utf-8") as f:
                report["benchmark"]=evaluate_predictions(rows,(json.loads(line) for line in f if line.strip()))
        a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    except (IntakeError, OSError, ValueError, TypeError, wave.Error):
        # Do not print private paths, identifiers or record contents.
        raise SystemExit("Intake rejected: verify local schema, consent, audio integrity and speaker partitions.")
if __name__=="__main__":
    main()
