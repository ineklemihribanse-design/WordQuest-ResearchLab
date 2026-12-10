"""Pinned Kokoro prosody control and Zipformer intelligibility proxy. No audio export."""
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
    # Prosody controllability, not inferred emotional state or listening quality.
    from scipy.signal import resample_poly,correlate
    from duplex_pipeline import zipformer
    from voice_real_pilot import tokens,distance
    asr=zipformer(cache)
    phrases=[("That is excellent.","That is excellent!"),("You did it.","You did it!"),("Are you ready.","Are you ready?"),("You understand now.","You understand now?"),("Take your time.","Take your time!"),("Let us try again.","Let us try again!"),("Would you like another example.","Would you like another example?"),("You want to continue.","You want to continue?")]
    def pitch(x):
        estimates=[]
        # Autocorrelation F0 proxy, 40ms frame, 20ms hop.
        for i in range(0,len(x)-960+1,480):
            f=x[i:i+960].astype(np.float64);f-=f.mean()
            if np.sqrt(np.mean(f*f))<.01:continue
            f*=np.hanning(len(f))
            c=correlate(f,f,mode='full',method='fft')[len(f)-1:]
            if c[0]<=0:continue
            lo,hi=60,320
            peaks=[j for j in range(lo,hi) if c[j]>=c[j-1] and c[j]>c[j+1] and c[j]/c[0]>=.35]
            if peaks:
                k=max(peaks,key=lambda j:c[j]);estimates.append(24000/k)
        return np.asarray(estimates)
    def recognize(x):
        y=resample_poly(x,2,3).astype('float32');stream=asr.create_stream()
        for j in range(0,len(y),1280):
            stream.accept_waveform(16000,y[j:j+1280])
            while asr.is_ready(stream):asr.decode_stream(stream)
        stream.accept_waveform(16000,np.zeros(4800,dtype='float32'));stream.input_finished()
        while asr.is_ready(stream):asr.decode_stream(stream)
        return asr.get_result(stream)
    for voice,accent,sid in [('Nicole','us',6),('Emma','gb',21)]:
        k=sherpa.OfflineTtsKokoroModelConfig(model=str(fp),voices=str(root/'voices.bin'),tokens=str(root/'tokens.txt'),data_dir=str(root/'espeak-ng-data'),lexicon=str(root/('lexicon-'+accent+'-en.txt')))
        cfg=sherpa.OfflineTtsConfig(model=sherpa.OfflineTtsModelConfig(kokoro=k,num_threads=2,provider='cpu',debug=False),max_num_sentences=1)
        assert cfg.validate()
        engine=sherpa.OfflineTts(cfg);engine.generate('Hello.',sid=sid,speed=1.)
        rows={}
        for mode,speed,idx in [('neutral',1.,0),('punctuation',1.,1),('slow',.85,0),('fast',1.15,0)]:
            batch=[]
            for pair in phrases:
                text=pair[idx];start=time.perf_counter();a=engine.generate(text,sid=sid,speed=speed);elapsed=time.perf_counter()-start
                x=np.asarray(a.samples,dtype='float32');assert a.sample_rate==24000 and len(x)>100 and np.isfinite(x).all()
                f=pitch(x);truth=tokens(text);hyp=tokens(recognize(x))
                batch.append(dict(seconds=len(x)/24000,rtf=elapsed/(len(x)/24000),f0=float(np.median(f)) if len(f)>=3 else None,final_f0=float(np.median(f[-5:])) if len(f)>=5 else None,words=len(truth),errors=distance(truth,hyp),voiced_frames=len(f),clip=float(np.mean(np.abs(x)>=.999))))
            rows[mode]=batch
            emit(experiment='lena_prosody_control',voice=voice,mode=mode,clips=len(batch),median_duration=float(np.median([v['seconds'] for v in batch])),median_rtf=float(np.median([v['rtf'] for v in batch])),pitch_coverage=sum(v['f0'] is not None for v in batch),median_f0_hz=float(np.median([v['f0'] for v in batch if v['f0'] is not None])) if any(v['f0'] is not None for v in batch) else None,asr_proxy_wer=sum(v['errors'] for v in batch)/sum(v['words'] for v in batch),max_clip=max(v['clip'] for v in batch),release_eligible=False,scope='synthesized speech; ASR lexical proxy and autocorrelation F0, not human intelligibility or emotion')
        ref=rows['neutral']
        for mode in ('punctuation','slow','fast'):
            v=rows[mode];ratios=[b['seconds']/a['seconds'] for a,b in zip(ref,v)]
            pitch_delta=[12*np.log2(b['final_f0']/a['final_f0']) for a,b in zip(ref,v) if a['final_f0'] and b['final_f0']]
            emit(experiment='lena_prosody_paired',voice=voice,mode=mode,median_duration_ratio=float(np.median(ratios)),median_final_pitch_delta_semitones=float(np.median(pitch_delta)) if pitch_delta else None,pitch_pairs=len(pitch_delta),release_eligible=False)
        del engine;gc.collect()
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
