"""SpeechData v0.2: private, deterministic speaker-disjoint manifest assembly.
No network, private audio upload, synthetic labels, or automatic approval.
A custodian freezes assignments before annotation and keeps the salt private.
"""
import argparse, hashlib, json, pathlib, re, sys, tempfile, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from validate_private_phoneme_manifest import validate as validate_manifest
from audit_turkish_edit_readiness import readiness
from source_registry import validate, require, valid_id

def assign(speaker,salt):
    require(valid_id(speaker) and isinstance(salt,bytes) and len(salt)>=32,"invalid split inputs")
    # Stable salted speaker partition; never use phone labels or outcomes.
    import hmac
    n=int.from_bytes(hmac.digest(salt,speaker.encode("utf8"),"sha256")[:8],"big")/2**64
    return "train" if n<.55 else "validation" if n<.75 else "test"

def index(rows,key):
    out={}
    for r in rows:
        value=r.get(key);require(valid_id(value) and value not in out,"invalid or duplicate ID");out[value]=r
    return out

def assemble(sources,segments,labels,assignments,salt,root):
    source,_=validate(sources); seg=index(segments,"segment_id"); lab=index(labels,"segment_id")
    frozen=index(assignments,"speaker_id")
    require(set(lab)<=set(seg),"unknown labeled segment")
    # Require pre-frozen assignment for every registered approved speaker.
    for r in source.values():
        if r["status"]!="approved":continue
        sp=r["speaker_id"];require(sp in frozen,"missing frozen speaker split")
        require(frozen[sp].get("split")==assign(sp,salt),"split changed")
    rows=[]
    for k,y in lab.items():
        s=seg[k];r=source.get(s.get("source_id"))
        require(r and r["status"]=="approved","source no longer approved")
        require(s.get("speaker_id")==r["speaker_id"],"speaker mismatch")
        require(s.get("sha256")==y.get("segment_sha256"),"label/audio mismatch")
        require(s.get("annotation_status")=="unverified" and s.get("quality",{}).get("status")=="review","segment state mismatch")
        require(y.get("label_status")=="human_reviewed","unverified model labels forbidden")
        require(y.get("adjudication_status") in ("agreed","adjudicated"),"unresolved annotation")
        require(y.get("quality_status")=="usable","unusable label")
        # IDs refer to private evidence; they do not establish permission by themselves.
        rows.append(dict(schema="wq-phoneme-intake-v1",speaker_id=r["speaker_id"],consent_record_id=r["speaker_permission_id"],
          adult_confirmed=True,self_reported_l1=r["self_reported_l1"],research_permission=True,commercial_training_permission=r["commercial_training_permission"],use_scope=r.get("use_scope","commercial_allowed"),
          split=frozen[r["speaker_id"]]["split"],session_id=r["source_id"],prompt_id=k,audio_path=s["audio_path"],sha256=s["sha256"],sample_rate=16000,
          reference_phones=y["reference_phones"],actual_phone_sequence=y["actual_phone_sequence"],annotator_1=y["annotator_1"],annotator_2=y["annotator_2"],
          adjudication_status=y["adjudication_status"],acceptable_variant=y["acceptable_variant"],quality_status="usable"))
    require(bool(rows),"no human reviewed data")
    intake=validate_manifest(rows,root)
    return rows,dict(intake=intake,turkish_readiness=readiness(rows),release_approved=False,aggregate_only=True)

class Tests(unittest.TestCase):
    def test_assignment(self):
        salt=b"fixture-only-not-a-real-secret-"*2
        a=assign("speaker_a",salt)
        self.assertEqual(a,assign("speaker_a",salt))
        self.assertIn(a,("train","validation","test"))
        with self.assertRaises(ValueError):assign("speaker_a",b"short")
    def test_empty(self):
        with self.assertRaises(ValueError):assemble([],[],[],[],b"a"*32,pathlib.Path("."))
    def test_unverified(self):
        from source_registry import Tests as RegistryTests
        r=RegistryTests().approved();salt=b"a"*32
        s=dict(segment_id="s",source_id=r["source_id"],speaker_id=r["speaker_id"],sha256="c"*64,quality={"status":"review"},annotation_status="unverified")
        y=dict(segment_id="s",segment_sha256="c"*64,label_status="unverified")
        a=dict(speaker_id=r["speaker_id"],split=assign(r["speaker_id"],salt))
        with self.assertRaises(ValueError):assemble([r],[s],[y],[a],salt,pathlib.Path("."))
    def test_full_pipeline(self):
        from source_registry import Tests as RegistryTests
        import wave,array,math
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td);audio=root/"s.wav"
            with wave.open(str(audio),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000)
                f.writeframes(array.array("h",[int(4000*math.sin(2*math.pi*200*i/16000)) for i in range(8000)]).tobytes())
            sha=hashlib.sha256(audio.read_bytes()).hexdigest()
            r=dict(RegistryTests().approved(),use_scope="personal_research_only",commercial_training_permission=False);salt=b"a"*32
            s=dict(segment_id="s",source_id=r["source_id"],speaker_id=r["speaker_id"],sha256=sha,audio_path="s.wav",quality={"status":"review"},annotation_status="unverified")
            y=dict(segment_id="s",segment_sha256=sha,label_status="human_reviewed",adjudication_status="agreed",quality_status="usable",
                reference_phones=["θ"],actual_phone_sequence=["t"],annotator_1="h1",annotator_2="h2",acceptable_variant=False)
            a=dict(speaker_id=r["speaker_id"],split=assign(r["speaker_id"],salt))
            rows,report=assemble([r],[s],[y],[a],salt,root)
            self.assertEqual(len(rows),1);self.assertFalse(report["release_approved"])
            self.assertFalse(rows[0]["commercial_training_permission"]);self.assertEqual(rows[0]["use_scope"],"personal_research_only")
            bad=dict(a,split="test" if a["split"]!="test" else "train")
            with self.assertRaises(ValueError):assemble([r],[s],[y],[bad],salt,root)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    for key in ("registry","segments","labels","assignments","salt-file","audio-root","output","report"):
        p.add_argument("--"+key,type=pathlib.Path)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not all((a.registry,a.segments,a.labels,a.assignments,a.salt_file,a.audio_root,a.output,a.report)):p.error("private input paths required")
    try:
        read=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        rows,rep=assemble(read(a.registry),read(a.segments),read(a.labels),read(a.assignments),a.salt_file.read_bytes(),a.audio_root)
        with a.output.open("x",encoding="utf8") as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        a.report.write_text(json.dumps(rep,indent=2))
    except Exception:raise SystemExit("Manifest assembly rejected; no private details logged.")
