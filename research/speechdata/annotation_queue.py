"""SpeechData v0.1 private annotation queue.
Model proposals can guide review but never become verified labels automatically.
The two annotators must independently transcribe the heard phone sequence.
"""
import hashlib, json, pathlib, argparse, re, sys, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from validate_private_phoneme_manifest import edits, phone_list
from source_registry import require, valid_id, validate

def build_queue(segments,proposals):
    by={};seen=set();result=[]
    for s in segments:
        k=s.get("segment_id");require(valid_id(k) and k not in by,"duplicate segment")
        require(s.get("annotation_status")=="unverified" and s.get("quality",{}).get("status")=="review","invalid segment state")
        by[k]=s
    for r in proposals:
        k=r.get("segment_id");require(k in by and k not in seen,"duplicate or unknown proposal");seen.add(k)
        require(r.get("segment_sha256")==by[k]["sha256"],"proposal audio mismatch")
        require(phone_list(r.get("reference_phones")),"reference phones missing")
        hypotheses=r.get("hypotheses")
        require(isinstance(hypotheses,list) and len(hypotheses)<=4,"invalid proposals")
        models=set();seq=[]
        for h in hypotheses:
            require(valid_id(h.get("model_id")) and h["model_id"] not in models,"duplicate model")
            models.add(h["model_id"])
            require(isinstance(h.get("model_sha256"),str) and re.fullmatch("[a-f0-9]{64}",h["model_sha256"]),"unversioned model")
            require(h.get("status") in ("decoded","abstain"),"invalid decoding status")
            if h["status"]=="decoded":
                require(phone_list(h.get("phones")),"invalid proposed phones");seq.append(h["phones"])
            else:require(h.get("phones") is None,"abstention cannot include labels")
        ref=r["reference_phones"];distinct={tuple(s) for s in seq}
        if len(seq)<2:priority="insufficient_model_evidence"
        elif len(distinct)>1:priority="model_disagreement"
        else:
            dist,mandatory,possible=edits(ref,seq[0])
            priority="possible_error" if dist else "clean_control"
        result.append(dict(segment_id=k,segment_sha256=r["segment_sha256"],reference_phones=ref,
            hypotheses=hypotheses,review_priority=priority,label_status="unverified",verified=False))
    require(set(by)==seen,"all segments must have explicit proposal or abstention")
    return result

def accept_labels(queue,reviews):
    by={r["segment_id"]:r for r in queue};seen=set();out=[]
    for r in reviews:
        k=r.get("segment_id");require(k in by and k not in seen,"unknown/duplicate review");seen.add(k)
        q=by[k];require(r.get("segment_sha256")==q["segment_sha256"],"audio changed")
        a,b=r.get("annotator_1"),r.get("annotator_2")
        require(valid_id(a) and valid_id(b) and a!=b,"two independent reviewers needed")
        require(r.get("independent_blind_transcriptions") is True,"blind review required")
        one,two=r.get("phones_1"),r.get("phones_2")
        require(phone_list(one) and phone_list(two),"invalid human transcription")
        require(type(r.get("acceptable_variant")) is bool,"explicit variant review required")
        if one==two:actual=one;status="agreed"
        else:
            c=r.get("adjudicator")
            require(valid_id(c) and c not in (a,b) and phone_list(r.get("adjudicated_phones")),"unresolved disagreement")
            actual=r["adjudicated_phones"];status="adjudicated"
        require(r.get("quality_status")=="usable","human audio quality review required")
        d,mandatory,possible=edits(q["reference_phones"],actual)
        out.append(dict(segment_id=k,segment_sha256=q["segment_sha256"],reference_phones=q["reference_phones"],actual_phone_sequence=actual,
            annotator_1=a,annotator_2=b,adjudication_status=status,acceptable_variant=r["acceptable_variant"],quality_status="usable",
            exact_localization_ambiguous=mandatory!=possible or len(mandatory)!=d,label_status="human_reviewed"))
    return out

class Tests(unittest.TestCase):
    def fixture(self):
        s=dict(segment_id="s",sha256="a"*64,quality={"status":"review"},annotation_status="unverified")
        p=dict(segment_id="s",segment_sha256="a"*64,reference_phones=["θ"],hypotheses=[
            dict(model_id="a",model_sha256="b"*64,status="decoded",phones=["t"]),
            dict(model_id="b",model_sha256="c"*64,status="decoded",phones=["t"])])
        return s,p
    def test_agreement_is_not_truth(self):
        s,p=self.fixture();q=build_queue([s],[p])[0]
        self.assertEqual(q["review_priority"],"possible_error");self.assertFalse(q["verified"])
        self.assertEqual(accept_labels([q],[]),[])
    def test_review(self):
        s,p=self.fixture();q=build_queue([s],[p])
        r=dict(segment_id="s",segment_sha256="a"*64,annotator_1="h1",annotator_2="h2",independent_blind_transcriptions=True,
          phones_1=["t"],phones_2=["θ"],quality_status="usable",acceptable_variant=False)
        with self.assertRaises(ValueError):accept_labels(q,[r])
        r.update(adjudicator="h3",adjudicated_phones=["t"])
        self.assertEqual(accept_labels(q,[r])[0]["adjudication_status"],"adjudicated")
    def test_missing(self):
        s,p=self.fixture()
        with self.assertRaises(ValueError):build_queue([s],[])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--segments",type=pathlib.Path);p.add_argument("--proposals",type=pathlib.Path)
    p.add_argument("--reviews",type=pathlib.Path);p.add_argument("--output",type=pathlib.Path)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not all((a.segments,a.proposals,a.output)):p.error("private inputs required")
    try:
        read=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        q=build_queue(read(a.segments),read(a.proposals))
        rows=accept_labels(q,read(a.reviews)) if a.reviews else q
        with a.output.open("x",encoding="utf8") as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    except Exception:raise SystemExit("Private annotation request rejected; no private content logged.")
