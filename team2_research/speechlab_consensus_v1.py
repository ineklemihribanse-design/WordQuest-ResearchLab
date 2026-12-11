"""Paired Cohere and full Zipformer selective agreement; independent speaker calibration/eval on reused cohort."""
import hashlib,json,math,re,time,urllib.request,urllib.error,io,statistics,gc
from pathlib import Path
from collections import Counter
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from huggingface_hub import HfApi,snapshot_download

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

from nextgen_candidate_admission import prepare_native,CATALOG
import tempfile,torch
from transformers import AutoProcessor,AutoModelForSpeechSeq2Seq
torch.set_num_threads(2)
rng=np.random.default_rng(762);conditions={'clean':fixtures}
for snr in (10,0):
    z=[]
    for x,ref in fixtures:
        noise=rng.normal(size=len(x)).astype(np.float32)
        scale=np.sqrt((np.mean(x*x)+1e-10)/(np.mean(noise*noise)+1e-10))*10**(-snr/20)
        v=x+noise*scale;v=v/max(1.,float(np.max(np.abs(v)))/.95)
        z.append((v.astype(np.float32),ref))
    conditions[str(snr)+'dB']=z

from duplex_pipeline import zipformer
with tempfile.TemporaryDirectory() as w:
    rec=zipformer(Path(w))
    folder,m=prepare_native(CATALOG['cohere_nano'],w)
    processor=AutoProcessor.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSpeechSeq2Seq.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32).eval()
    rows=[]
    for condition,clips in conditions.items():
        for i,(x,ref) in enumerate(clips):
            t=time.perf_counter();stream=rec.create_stream()
            for j in range(0,len(x),320):
                stream.accept_waveform(16000,x[j:j+320])
                while rec.is_ready(stream):rec.decode_stream(stream)
            stream.accept_waveform(16000,np.zeros(4800,dtype=np.float32));stream.input_finished()
            while rec.is_ready(stream):rec.decode_stream(stream)
            fast=words(rec.get_result(stream));fast_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter()
            inputs=processor.apply_transcription_request(x,language='en',transcript_mode='verbatim').to(model.device,dtype=model.dtype)
            with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=128)
            decoded=processor.decode(out,skip_special_tokens=True,audio_chunk_index=inputs['audio_chunk_index'])
            assert len(decoded)==1
            slow=words(decoded[0]);slow_ms=(time.perf_counter()-t)*1000
            agree=1-distance(fast,slow)/max(1,len(fast),len(slow)) if fast and slow else 0.
            rows.append((i,condition,ref,fast,slow,agree,fast_ms,slow_ms))
    def metric(rr,t):
        chosen=[r for r in rr if r[4] and r[3] and r[5]>=t]
        n=sum(len(r[2]) for r in chosen);errors=sum(distance(r[2],r[4]) for r in chosen)
        return dict(total=len(rr),accepted=len(chosen),coverage=len(chosen)/max(1,len(rr)),accepted_wer=errors/n if n else None,accepted_words=n,all_cohere_wer=sum(distance(r[2],r[4]) for r in rr)/sum(len(r[2]) for r in rr),all_fast_wer=sum(distance(r[2],r[3]) for r in rr)/sum(len(r[2]) for r in rr),p95_sequential_cpu_ms=float(np.percentile([r[6]+r[7] for r in rr],95)))
    cal=[r for r in rows if r[0]%2==0];dev=[r for r in rows if r[0]%2==1]
    grid=[(t,metric(cal,t)) for t in (.25,.4,.5,.6,.7,.8,.9,1.)]
    ok=[z for z in grid if z[1]['coverage']>=.5 and z[1]['accepted_wer'] is not None and z[1]['accepted_wer']<=.10]
    t,c=max(ok,key=lambda z:z[1]['coverage']) if ok else (1.01,metric(cal,1.01))
    d=metric(dev,t)
    print(json.dumps(dict(experiment='speechlab_consensus_v1',threshold=t,cal=c,dev=d,frontier=[dict(threshold=x,cal=y,dev=metric(dev,x)) for x,y in grid],gate=bool(ok and d['coverage']>=.5 and d['accepted_wer'] is not None and d['accepted_wer']<=.10),release_eligible=False,scope='same reused adult read-speech cohort, speaker-disjoint even/odd, all noise versions grouped, target text proxy not actual spoken truth or phoneme diagnosis')),flush=True)
