"""SpeechData V0.4: deterministic offline review selection.
Training review can prioritize uncertainty and minimal pairs; validation/test
selection is independent of model predictions and uses a frozen speaker split.
No model output becomes a gold annotation. Private inputs/outputs only.
"""
import argparse, collections, hashlib, json, pathlib, unittest
from export_manifest import assign, index
from source_registry import require, valid_id

PAIR_TARGETS = (("θ","t"),("ð","d"),("w","v"),("ɪ","i"),("ɪ","iː"),("æ","ɛ"),("æ","e"))
PRIORITY = {"model_disagreement":0,"possible_error":1,"insufficient_model_evidence":2,"clean_control":3}

def order_key(salt, key):
    return hashlib.sha256(salt+b"\0"+key.encode("utf-8")).hexdigest()

def select(segments, queue, salt, limit_per_split=200, cap_per_speaker=20):
    require(type(limit_per_split) is int and 1<=limit_per_split<=10000,"invalid limit")
    require(type(cap_per_speaker) is int and 1<=cap_per_speaker<=1000,"invalid cap")
    by=index(segments,"segment_id");proposals=index(queue,"segment_id")
    require(set(by)==set(proposals),"incomplete proposal coverage")
    buckets=collections.defaultdict(list)
    for k,s in by.items():
        q=proposals[k];sp=s.get("speaker_id")
        require(valid_id(sp) and s.get("sha256")==q.get("segment_sha256"),"invalid identity")
        require(s.get("annotation_status")=="unverified" and s.get("quality",{}).get("status")=="review","invalid segment state")
        require(q.get("label_status")=="unverified" and q.get("verified") is False,"only unverified queue accepted")
        require(q.get("review_priority") in PRIORITY,"invalid queue priority")
        split=assign(sp,salt)
        phones=set(q["reference_phones"])
        target=any(a in phones or b in phones for a,b in PAIR_TARGETS)
        key=order_key(salt,k)
        # Holdout selection does NOT depend on proposed phones, model agreement,
        # predicted errors, review priority, or target word choice.
        rank=(PRIORITY[q["review_priority"]],not target,key) if split=="train" else (key,)
        buckets[split].append((rank,k,sp))
    output=[];summary={}
    for split in ("train","validation","test"):
        candidates=sorted(buckets[split])
        speakers=collections.Counter();chosen=[]
        # Round robin by speaker to avoid a single speaker consuming the budget.
        remaining=collections.defaultdict(list)
        for rank,k,sp in candidates:remaining[sp].append((rank,k))
        while remaining and len(chosen)<limit_per_split:
            for sp in sorted(remaining,key=lambda s:remaining[s][0][0]):
                if len(chosen)>=limit_per_split:break
                _,k=remaining[sp].pop(0);speakers[sp]+=1;chosen.append(k)
                if not remaining[sp] or speakers[sp]>=cap_per_speaker:del remaining[sp]
        # Only expose segment ID/hash, not expected or proposed phones, to
        # the blind annotator. Use separate playback assignment from private audio.
        for k in chosen:
            output.append(dict(segment_id=k,segment_sha256=by[k]["sha256"],split=split))
        summary[split]=dict(available=len(candidates),selected=len(chosen),speakers=len(speakers))
    return output,dict(partitions=summary,aggregate_only=True,release_approved=False,
      limitation="Review selection only. No labels, audio, model output or speaker IDs in aggregate report.")

class Tests(unittest.TestCase):
    def fixture(self):
        s=[];q=[]
        for i in range(100):
            k="s"+str(i);h=hashlib.sha256(k.encode()).hexdigest()
            s.append(dict(segment_id=k,speaker_id="sp"+str(i%20),sha256=h,annotation_status="unverified",quality={"status":"review"}))
            q.append(dict(segment_id=k,segment_sha256=h,label_status="unverified",verified=False,reference_phones=["θ"],review_priority="possible_error" if i%2 else "clean_control"))
        return s,q
    def test_holdout_independence(self):
        s,q=self.fixture();salt=b"x"*32
        a,r=select(s,q,salt,20,2)
        b,_=select(s,[dict(x,review_priority="model_disagreement",reference_phones=["z"]) for x in q],salt,20,2)
        self.assertEqual([x for x in a if x["split"]!="train"],[x for x in b if x["split"]!="train"])
        self.assertEqual(a,select(s,q,salt,20,2)[0])
        sp={x["segment_id"]:x["speaker_id"] for x in s}
        self.assertTrue(all(n<=2 for n in collections.Counter(sp[x["segment_id"]] for x in a).values()))
        self.assertFalse(r["release_approved"])
        self.assertTrue(all(set(x)=={"segment_id","segment_sha256","split"} for x in a))
    def test_invalid(self):
        s,q=self.fixture()
        with self.assertRaises(ValueError):select(s,q[:-1],b"x"*32)
        with self.assertRaises(ValueError):select(s,[dict(q[0],verified=True)]+q[1:],b"x"*32)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    for k in ("segments","queue","salt-file","output","report"):p.add_argument("--"+k,type=pathlib.Path)
    p.add_argument("--limit",type=int,default=200);p.add_argument("--cap",type=int,default=20)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not all((a.segments,a.queue,a.salt_file,a.output,a.report)):p.error("private input paths required")
    try:
        read=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        rows,report=select(read(a.segments),read(a.queue),a.salt_file.read_bytes(),a.limit,a.cap)
        with a.output.open("x",encoding="utf8") as f:
            for r in rows:f.write(json.dumps(r)+"\n")
        with a.report.open("x",encoding="utf8") as f:json.dump(report,f,indent=2)
    except Exception:raise SystemExit("Private review selection rejected; no private details logged.")
