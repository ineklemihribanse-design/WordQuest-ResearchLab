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
    for tag,p in [('fp32',fp),('int8',quant)]:
        rows={}
        for voice,accent,sid in [('Nicole','us',6),('Emma','gb',21)]:
            k=sherpa.OfflineTtsKokoroModelConfig(model=str(p),voices=str(root/'voices.bin'),tokens=str(root/'tokens.txt'),data_dir=str(root/'espeak-ng-data'),lexicon=str(root/('lexicon-'+accent+'-en.txt')))
            cfg=sherpa.OfflineTtsConfig(model=sherpa.OfflineTtsModelConfig(kokoro=k,num_threads=2,provider='cpu',debug=False),max_num_sentences=1)
            assert cfg.validate()
            start=time.perf_counter();engine=sherpa.OfflineTts(cfg);load=time.perf_counter()-start
            for i,prompt in enumerate(PROMPTS):
                for speed in (.85,1.,1.15):
                    start=time.perf_counter();a=engine.generate(prompt,sid=sid,speed=speed);elapsed=time.perf_counter()-start
                    x=np.asarray(a.samples,dtype=np.float32)
                    assert a.sample_rate==24000 and 100<len(x)<=60*24000 and np.isfinite(x).all()
                    duration=len(x)/24000;rms=float(np.sqrt(np.mean(x*x)))
                    assert rms>1e-5
                    rows[(voice,i,speed)]=dict(duration=duration,rms=rms,rtf=elapsed/duration,clipping=float(np.mean(np.abs(x)>=.999)))
            del engine;gc.collect();emit(event='voice_finished',model=tag,voice=voice,load_seconds=load)
        result[tag]=rows
    a,b=result['fp32'],result['int8'];assert a.keys()==b.keys()
    ratios=[b[k]['duration']/a[k]['duration'] for k in a]
    rms_db=[abs(20*np.log10(b[k]['rms']/a[k]['rms'])) for k in a]
    summary={m:dict(median_rtf=float(np.median([r['rtf'] for r in v.values()])),p95_rtf=float(np.percentile([r['rtf'] for r in v.values()],95)),max_clipping=max(r['clipping'] for r in v.values())) for m,v in result.items()}
    technical=all(.8<=r<=1.2 for r in ratios) and max(rms_db)<=6 and summary['int8']['max_clipping']<=max(.01,summary['fp32']['max_clipping']+.005)
    emit(experiment='team2_kokoro_int8_comparison',pairs=len(a),fp32_bytes=fp.stat().st_size,int8_bytes=quant.stat().st_size,model_reduction=float(1-quant.stat().st_size/fp.stat().st_size),duration_ratio_range=[min(ratios),max(ratios)],max_rms_delta_db=max(rms_db),metrics=summary,technical_gate_pass=bool(technical),release_eligible=False,scope='CPU synthesis signal checks only; no listening study, intelligibility, Android latency or native compatibility approval')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
