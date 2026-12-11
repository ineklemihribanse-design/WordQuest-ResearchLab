"""Matched learner ASR noise comparison from existing public SpeechOcean762 protocol. No private audio or transcript export."""
import hashlib,json,math,re,time,urllib.request,urllib.error,io,statistics,gc
from pathlib import Path
from collections import Counter
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from huggingface_hub import HfApi,snapshot_download
import sherpa_onnx
# SpeechOcean762, Zhang et al., Interspeech 2021, CC BY 4.0.
# Public upstream methods only. No private code, recordings, or per-person output.
rev="613968e3b0b789fc33936fb5eba1973176ba7d11"
base="https://raw.githubusercontent.com/jimbozhang/speechocean762/"+rev+"/"
fetch_stats=Counter()
class CorpusFetchError(RuntimeError): pass
def get(path):
    # Exact same pinned public Git revision through alternate mirrors.
    # Fail closed on invalid audio, never change corpus selection.
    sources=[("raw",base),("cdn","https://cdn.jsdelivr.net/gh/jimbozhang/speechocean762@"+rev+"/")]
    last="unknown"
    for attempt in range(3):
        for name,prefix in sources:
            try:
                req=urllib.request.Request(prefix+path,headers={"User-Agent":"Public-Model-Audit/1.0"})
                with urllib.request.urlopen(req,timeout=30) as response:
                    data=response.read()
                if path.lower().endswith(".wav") and (data[:4]!=b"RIFF" or data[8:12]!=b"WAVE"):
                    last="invalid_wav"
                    fetch_stats[name+":"+last]+=1
                    continue
                fetch_stats[name+":ok"]+=1
                return data
            except urllib.error.HTTPError as exc:
                last="HTTP_"+str(exc.code)
            except Exception as exc:
                last=type(exc).__name__
            fetch_stats[name+":"+last]+=1
        if attempt<2: time.sleep(2**attempt)
    raise CorpusFetchError(last)
def mapping(path):
    return dict(line.split(maxsplit=1) for line in get(path).decode().splitlines() if line.strip())
scores=json.loads(get("resource/scores.json"))
speakers=mapping("test/utt2spk")
ages=mapping("test/spk2age")
wavepaths=mapping("test/wav.scp")
from huggingface_hub import hf_hub_download
MODELS=[
 ("zipformer20m","csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17","d42f2d9f7ca24806fb667456a18a9f1b60f70d16",["encoder-epoch-99-avg-1.int8.onnx","decoder-epoch-99-avg-1.onnx","joiner-epoch-99-avg-1.int8.onnx","tokens.txt"]),
 ("zipformer_full","csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26","672fbf1b30579d6585301139bb363f42a0ad4a24",["encoder-epoch-99-avg-1.int8.onnx","decoder-epoch-99-avg-1.int8.onnx","joiner-epoch-99-avg-1.int8.onnx","tokens.txt"])]
def words(s):return re.findall(r"[a-z]+(?:'[a-z]+)?",str(s).lower())
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1]
assert distance(["a","b"],["a","c"])==1 and distance([],["x"])==1
# Fixed selection independent of model outputs: one utterance per adult speaker,
# and no repeated reference sentence. Corpus is Mandarin-L1 learners.
picked=[];seen_speakers=set();seen_text=set()
for uid in sorted(speakers,key=lambda u:hashlib.sha256(("compact-asr-v1:"+u).encode()).hexdigest()):
    spk=speakers[uid]
    if uid not in scores or uid not in wavepaths or spk not in ages or spk in seen_speakers:continue
    try:adult=float(ages[spk])>=18
    except ValueError:continue
    if not adult:continue
    ref=words(" ".join(w["text"] for w in scores[uid].get("words",[])))
    if not 3<=len(ref)<=18 or tuple(ref) in seen_text:continue
    raw=wavepaths[uid].strip().removeprefix("../").removeprefix("./")
    pattern=r"WAVE/SPEAKER[0-9]+/[0-9]+[.][Ww][Aa][Vv]"
    if not re.fullmatch(pattern,raw):raw="WAVE/SPEAKER"+spk+"/"+uid+".WAV"
    if not re.fullmatch(pattern,raw):continue
    picked.append((raw,ref));seen_speakers.add(spk);seen_text.add(tuple(ref))
    if len(picked)==40:break
assert len(picked)==40
fixtures=[]
for raw,ref in picked:
    x,sr=sf.read(io.BytesIO(get(raw)),dtype="float32")
    if x.ndim==2:x=x.mean(axis=1)
    if sr!=16000:
        g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
    assert x.size>0 and np.isfinite(x).all()
    fixtures.append((x.astype(np.float32),ref))
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
from tempfile import TemporaryDirectory
rng=np.random.default_rng(762)
conditions={"clean":fixtures}
for snr in (10,0):
    z=[]
    for x,ref in fixtures:
        noise=rng.normal(size=len(x)).astype(np.float32)
        scale=np.sqrt((np.mean(x*x)+1e-10)/(np.mean(noise*noise)+1e-10))*10**(-snr/20)
        v=x+noise*scale
        v=v/max(1.,float(np.max(np.abs(v)))/.95)
        z.append((v.astype(np.float32),ref))
    conditions[str(snr)+"dB"]=z
with TemporaryDirectory() as work:
    api=HfApi(token=False)
    for label,repo,revision,names in MODELS:
        m=api.model_info(repo,revision=revision,files_metadata=True)
        assert m.sha==revision and not m.private and not m.gated and license_is(m.card_data.license,'apache-2.0')
        if label=="zipformer_full":
            # Match the proven chunk-16-left-128 configuration by exact filename suffix.
            allnames=[v.rfilename for v in m.siblings]
            chosen=[]
            for role in ("encoder","decoder","joiner"):
                hits=[n for n in allnames if n.startswith("chunk-16-left-128/") and n.rsplit("/",1)[-1]==role+"-epoch-99-avg-1.int8.onnx"]
                if not hits:
                    hits=[n for n in allnames if n==role+"-epoch-99-avg-1.int8.onnx" or ("chunk-16-left-128" in n and role in n and n.endswith(".int8.onnx"))]
                assert len(hits)==1,(role,len(hits))
                chosen.append(hits[0])
            names=chosen+["tokens.txt"]
        paths=[verify_file(api,repo,m,n,work,"model") for n in names]
        t=time.perf_counter()
        rec=sherpa_onnx.OnlineRecognizer.from_transducer(encoder=str(paths[0]),decoder=str(paths[1]),joiner=str(paths[2]),tokens=str(paths[3]),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method="greedy_search",provider="cpu",enable_endpoint_detection=False)
        print(json.dumps(dict(event="learner_asr_load",model=label,revision=revision,bytes=sum(p.stat().st_size for p in paths),seconds=time.perf_counter()-t)),flush=True)
        for condition,clips in conditions.items():
            e=w=empty=0;lat=[];rtf=[]
            for x,ref in clips:
                stream=rec.create_stream();start=time.perf_counter();first=None
                for j in range(0,len(x),320):
                    stream.accept_waveform(16000,x[j:j+320])
                    while rec.is_ready(stream):rec.decode_stream(stream)
                    if first is None and rec.get_result(stream).strip():first=min(j+320,len(x))/16000
                t=time.perf_counter();stream.accept_waveform(16000,np.zeros(4800,dtype=np.float32));stream.input_finished()
                while rec.is_ready(stream):rec.decode_stream(stream)
                hyp=words(rec.get_result(stream));e+=distance(ref,hyp);w+=len(ref);empty+=not hyp
                lat.append((time.perf_counter()-t)*1000);rtf.append((time.perf_counter()-start)/(len(x)/16000))
            print(json.dumps(dict(experiment="matched_adult_learner_asr",model=label,condition=condition,clips=len(clips),words=w,errors=e,wer=e/w,empty=empty,p95_final_cpu_ms=float(np.percentile(lat,95)),median_rtf=float(np.median(rtf)),release_eligible=False,scope="SpeechOcean762 adult Mandarin-L1 read speech, same cohort as prior compact test, synthetic noise, not learner pronunciation error diagnosis")),flush=True)
        del rec;gc.collect()
