"""Compare pinned Kokoro FP32 and INT8 using identical frontend assets and prompts.
CPU research only: no Android build, no audio export, no perceptual-quality claim.
"""
import hashlib,json,pathlib,tempfile,time,gc
import numpy as np
from huggingface_hub import HfApi,hf_hub_download
import sherpa_onnx as sherpa
FP=('csukuangfj/kokoro-multi-lang-v1_0','f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b')
INT=('csukuangfj/kokoro-int8-multi-lang-v1_0','2a360693d79b88b49b88e29aec2b53577f41f206')
PROMPTS=('Ship. Sheep. Three. Tree.','I would like to practise English today.','Could you explain the difference between these words?','She has been studying for two hours.','First, read the sentence. Then say it aloud.','The weather is wonderful, although it is cold.')
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(work):
    api=HfApi(token=False);cache=pathlib.Path(work)
    def meta(pair):
        r,v=pair;m=api.model_info(r,revision=v,files_metadata=True)
        assert m.sha==v and not m.private and not m.gated
        return {s.rfilename:s for s in m.siblings}
    fs=meta(FP);qs=meta(INT)
    def fetch(pair,s):
        assert isinstance(s.size,int) and 0<s.size<=500*1024**2
        p=pathlib.Path(hf_hub_download(pair[0],s.rfilename,revision=pair[1],cache_dir=cache,token=False))
        assert p.stat().st_size==s.size
        if s.lfs:assert digest(p)==s.lfs.sha256
        else:
            raw=p.read_bytes();assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==s.blob_id
        return p
    for pair,ss in ((FP,fs),(INT,qs)):
        license=fetch(pair,ss['LICENSE']).read_text()
        assert 'Apache' in license or 'MIT License' in license
    candidates=[s for n,s in qs.items() if '/' not in n and n.endswith('.onnx') and 'int8' in n.lower()]
    if not candidates:
        candidates=[s for n,s in qs.items() if n=='model.onnx' and s.size<fs['model.onnx'].size]
    assert len(candidates)==1,'unexpected quantized model inventory'
    fp=fetch(FP,fs['model.onnx']);quant=fetch(INT,candidates[0])
    assert digest(fp)=='b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11'
    assert quant.stat().st_size<fp.stat().st_size
    required=['voices.bin','tokens.txt','lexicon-us-en.txt','lexicon-gb-en.txt']
    required += sorted(n for n in qs if n.startswith('espeak-ng-data/') and qs[n].size)
    assert 10<len(required)<1000 and sum(qs[n].size for n in required)<150*1024**2
    paths={n:fetch(INT,qs[n]) for n in required};root=paths['voices.bin'].parent
    assert digest(paths['voices.bin'])=='1c5a5b983d3d50d8586d437a51f3faa2da7919ce76a013c081e65671a3447c29'
    assert all(p==root/n for n,p in paths.items())
    emit(event='kokoro_sources',fp_revision=FP[1],int8_revision=INT[1],fp_bytes=fp.stat().st_size,int8_bytes=quant.stat().st_size,int8_sha256=digest(quant),frontend_bytes=sum(p.stat().st_size for p in paths.values()),scope='pinned source integrity; redistribution rights not independently adjudicated')
    result={}
    # Same prompts, same frontend, one warmup per voice and configuration.
    # No tuning on device and no perceptual equivalence claim.
    for threads in (1,2,4):
        for tag,p in [('fp32',fp),('int8',quant)]:
            rows=[]
            for voice,accent,sid in [('Nicole','us',6),('Emma','gb',21)]:
                k=sherpa.OfflineTtsKokoroModelConfig(model=str(p),voices=str(root/'voices.bin'),tokens=str(root/'tokens.txt'),data_dir=str(root/'espeak-ng-data'),lexicon=str(root/('lexicon-'+accent+'-en.txt')))
                cfg=sherpa.OfflineTtsConfig(model=sherpa.OfflineTtsModelConfig(kokoro=k,num_threads=threads,provider='cpu',debug=False),max_num_sentences=1)
                assert cfg.validate()
                start=time.perf_counter();engine=sherpa.OfflineTts(cfg);load=time.perf_counter()-start
                warm=engine.generate('Hello.',sid=sid,speed=1.0)
                assert warm.sample_rate==24000 and len(warm.samples)>100
                for prompt in PROMPTS:
                    for mode in ('whole','sentence'):
                        parts=[prompt] if mode=='whole' else [x.strip()+'.' for x in prompt.replace('?','.').split('.') if x.strip()]
                        t0=time.perf_counter();first=None;n=0
                        for part in parts:
                            a=engine.generate(part,sid=sid,speed=1.0)
                            if first is None:first=time.perf_counter()-t0
                            x=np.asarray(a.samples,dtype=np.float32)
                            assert a.sample_rate==24000 and len(x)>100 and np.isfinite(x).all()
                            n+=len(x)
                        elapsed=time.perf_counter()-t0
                        rows.append(dict(mode=mode,first_ms=first*1000,rtf=elapsed/(n/24000),seconds=n/24000))
                del engine;gc.collect()
                emit(event='kokoro_thread_voice_done',model=tag,threads=threads,voice=voice,load_seconds=load)
            for mode in ('whole','sentence'):
                q=[r for r in rows if r['mode']==mode]
                emit(experiment='kokoro_thread_sentence_sweep',model=tag,threads=threads,mode=mode,records=len(q),median_rtf=float(np.median([r['rtf'] for r in q])),p95_rtf=float(np.percentile([r['rtf'] for r in q],95)),p95_first_buffer_ms=float(np.percentile([r['first_ms'] for r in q],95)),model_bytes=p.stat().st_size,scope='CPU only, first synchronous buffer not hardware playback; segmentation may change prosody',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
