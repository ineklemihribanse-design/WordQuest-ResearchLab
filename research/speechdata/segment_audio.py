"""Offline quality segmentation of an authorized source WAV.
Segment requests are explicit human-reviewed time ranges, not auto-detected
phonemes. Writes only into an empty private output directory.
"""
import argparse, array, hashlib, json, math, pathlib, re, sys, tempfile, unittest, wave
from source_registry import validate, require, valid_id

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def quality(pcm,rate):
    n=len(pcm);require(n>0,"empty PCM")
    rms=math.sqrt(sum((x/32768.)**2 for x in pcm)/n)
    dc=abs(sum(pcm)/(n*32768.))
    clipped=sum(abs(x)>=32760 for x in pcm)/n
    # Frame activity proxy, not SNR, speaker identity or phoneme correctness.
    step=max(1,rate//50);blocks=[pcm[i:i+step] for i in range(0,n,step)]
    active=sum(math.sqrt(sum((x/32768.)**2 for x in b)/len(b))>=.006 for b in blocks)/len(blocks)
    problems=[]
    if not .35<=n/rate<=8:problems.append("duration")
    if rms<.008:problems.append("quiet")
    if clipped>.01:problems.append("clipping")
    if dc>.05:problems.append("dc_offset")
    if active<.2:problems.append("low_activity")
    return dict(duration_seconds=n/rate,rms=rms,clipped_fraction=clipped,dc_offset=dc,active_frame_fraction=active,status="review" if not problems else "rejected",reasons=problems)
def segment(sources,requests,root,out):
    by_id,_=validate(sources);root=root.resolve(strict=True);out=out.resolve()
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),"output must be empty")
    require(out!=root and not out.is_relative_to(root) and not root.is_relative_to(out),"separate private output required")
    seen=set();ranges={};cache={};results=[]
    # Validate all requested segments before writing.
    for r in requests:
        sid=r.get("source_id");src=by_id.get(sid)
        require(src and src["status"]=="approved","source not approved")
        seg=r.get("segment_id");require(valid_id(seg) and seg not in seen,"duplicate segment");seen.add(seg)
        require(r.get("reviewed_single_speaker") is True and r.get("reviewed_english") is True,"manual segment review required")
        require(isinstance(r.get("reference_text"),str) and 0<len(r["reference_text"].strip())<=500,"missing reference text")
        rel=pathlib.Path(r.get("source_wav",""));require(not rel.is_absolute() and ".." not in rel.parts,"invalid path")
        path=(root/rel).resolve(strict=True);require(path.is_relative_to(root) and path.is_file(),"outside private input")
        if path not in cache:
            cache[path]=digest(path)
        require(cache[path]==src["asset_sha256"],"source hash mismatch")
        start,end=r.get("start_ms"),r.get("end_ms")
        require(type(start) is int and type(end) is int and 0<=start<end and 350<=end-start<=8000,"invalid interval")
        prior=ranges.setdefault(cache[path],[])
        require(not any(start<b and a<end for a,b in prior),"overlapping source intervals")
        prior.append((start,end))
        with wave.open(str(path),"rb") as f:
            rate=f.getframerate();require(rate==16000 and f.getnchannels()==1 and f.getsampwidth()==2 and f.getcomptype()=="NONE","convert authorized source to mono PCM16 16kHz before registering")
            a=start*rate//1000;b=end*rate//1000;require(b<=f.getnframes(),"interval outside audio")
            f.setpos(a);raw=f.readframes(b-a)
        pcm=array.array("h");pcm.frombytes(raw)
        if sys.byteorder!="little":pcm.byteswap()
        q=quality(pcm,rate)
        results.append((r,src,raw,q))
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r,src,raw,q in results:
        if q["status"]=="rejected":continue
        name=r["segment_id"]+".wav";dest=out/name
        with wave.open(str(dest),"wb") as f:
            f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(raw)
        rows.append(dict(segment_id=r["segment_id"],source_id=r["source_id"],speaker_id=src["speaker_id"],sha256=digest(dest),audio_path=name,reference_text=r["reference_text"],start_ms=r["start_ms"],end_ms=r["end_ms"],quality=q,annotation_status="unverified"))
    (out/"private_segments.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    return dict(requested=len(results),reviewable=len(rows),rejected=len(results)-len(rows),release_approved=False,aggregate_only=True)

class Tests(unittest.TestCase):
    def test_quality(self):
        self.assertEqual(quality([0]*16000,16000)["status"],"rejected")
        self.assertEqual(quality([32767]*16000,16000)["status"],"rejected")
        self.assertEqual(quality([int(4000*math.sin(2*math.pi*190*i/16000)) for i in range(16000)],16000)["status"],"review")
    def test_segment(self):
        from source_registry import Tests as RegistryTests
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td)/"input";root.mkdir();out=pathlib.Path(td)/"out";path=root/"fixture.wav"
            pcm=array.array("h",(int(4000*math.sin(2*math.pi*190*i/16000)) for i in range(16000)))
            if sys.byteorder!="little":pcm.byteswap()
            with wave.open(str(path),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(pcm.tobytes())
            r=RegistryTests().approved();r["asset_sha256"]=digest(path)
            req=dict(source_id=r["source_id"],segment_id="s1",source_wav="fixture.wav",start_ms=0,end_ms=500,reviewed_single_speaker=True,reviewed_english=True,reference_text="Synthetic fixture")
            self.assertEqual(segment([r],[req],root,out)["reviewable"],1)
            with self.assertRaises(ValueError):segment([r],[req,dict(req,segment_id="s2")],root,pathlib.Path(td)/"other")
            with self.assertRaises(ValueError):segment([dict(r,status="candidate")],[req],root,pathlib.Path(td)/"other")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    for name in ("registry","requests","audio-root","output","report"):p.add_argument("--"+name,type=pathlib.Path)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not all((a.registry,a.requests,a.audio_root,a.output,a.report)):p.error("private inputs required")
    try:
        read=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        q=segment(read(a.registry),read(a.requests),a.audio_root,a.output)
        a.report.write_text(json.dumps(q,indent=2))
    except Exception:raise SystemExit("Private segmentation rejected; no source data logged.")
