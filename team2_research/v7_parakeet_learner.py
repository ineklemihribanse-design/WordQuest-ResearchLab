"""ASR V5 adult L2 read-speech comparison. Only SHA-verified SpeechOcean762
public TRAIN copy in private HF. Reference prompt != verbatim transcription.
All third-party logs suppressed; no private paths, text, identifiers or raw data.
"""
import argparse,pathlib,io,hashlib,contextlib,os,logging,collections,time,json,sys
import numpy as np
from owner_hf_learner_train import acquire,TRAIN_SHA
from voice_real_pilot import tokens,distance,license_is
from stream_scale import partition
from duplex_pipeline import zipformer
from model_upgrade_queue import model_assets
from streaming_zipformer_queue import verify_file
def run(work,report):
    import pyarrow.parquet as pq,soundfile as sf,sherpa_onnx as so
    from huggingface_hub import HfApi
    path=acquire(work)
    if path is None:report.append(dict(status='BLOCKED_NO_VERIFIED_PUBLIC_TRAIN_COPY'));return
    p=pq.ParquetFile(path);assert {'speaker','age','audio','text'}<=set(p.schema_arrow.names)
    # Draw only from verified public train copy, not unknown private records.
    cap=768;rows=[];speakers=collections.Counter();seen=set();excluded=0;scanned=0
    for batch in p.iter_batches(batch_size=8,columns=['speaker','age','audio','text']):
        for r in batch.to_pylist():
            scanned+=1
            if not isinstance(r['age'],(float,int)) or r['age']<18:excluded+=1;continue
            sid=str(r['speaker'])
            if partition('so762:'+sid)!='dev' or speakers[sid]>=64:continue
            raw=r['audio']['bytes'];h=hashlib.sha256(raw).hexdigest()
            if h in seen:continue
            x,sr=sf.read(io.BytesIO(raw),dtype='float32');ref=tokens(r['text'])
            if sr!=16000 or x.ndim!=1 or not 1<=len(x)/sr<=20 or not np.isfinite(x).all() or not ref:continue
            rows.append((x,ref));seen.add(h);speakers[sid]+=1
            if len(rows)>=cap:break
        if len(rows)>=cap:break
    assert len(rows)>=100 and len(speakers)>=6
    report.append(dict(event='learner_asr_coverage',source='SpeechOcean762 verified public train',sha256=TRAIN_SHA,records=len(rows),speakers=len(speakers),scanned=scanned,excluded_minor_or_unknown=excluded,official_test_opened=False,hours=sum(len(x) for x,_ in rows)/57600000,scope='adult L2 read prompt, not human verbatim gold'))
    api=HfApi(token=False);main=zipformer(work)
    repo='csukuangfj/sherpa-onnx-moonshine-tiny-en-int8';names=['preprocess.onnx','encode.int8.onnx','uncached_decode.int8.onnx','cached_decode.int8.onnx','tokens.txt']
    m,f=model_assets(api,repo,work,names,'Permission is hereby granted')
    moon=so.OfflineRecognizer.from_moonshine(preprocessor=str(f[names[0]]),encoder=str(f[names[1]]),uncached_decoder=str(f[names[2]]),cached_decoder=str(f[names[3]]),tokens=str(f[names[4]]),num_threads=1,provider='cpu')
    origin=api.model_info('nvidia/parakeet-tdt-0.6b-v3',revision='541d1f99c6b0c3cd0b11a95167540bb8edefd82b',files_metadata=True)
    assert license_is(origin.card_data.license,'cc-by-4.0')
    repo='csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8';meta=api.model_info(repo,revision='ed5d745623472f97cfc2e6c2916ee248798fc5a8',files_metadata=True)
    assert license_is(meta.card_data.license,'cc-by-4.0') and not meta.gated and not meta.private
    names=('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt')
    specs={s.rfilename:s for s in meta.siblings};assert sum(specs[n].size for n in names)<=1024**3
    f={n:verify_file(api,repo,meta,n,work,'model') for n in names}
    para=so.OfflineRecognizer.from_transducer(encoder=str(f[names[0]]),decoder=str(f[names[1]]),joiner=str(f[names[2]]),tokens=str(f[names[3]]),num_threads=2,sample_rate=16000,feature_dim=80,model_type='nemo_transducer',provider='cpu')
    report.append(dict(event='parakeet_model_verified',model_revision=meta.sha,upstream_revision=origin.sha,model_bytes=sum(p.stat().st_size for p in f.values())))
    def recognize(model,x,online):
        s=model.create_stream()
        if online:
            for j in range(0,len(x),1280):
                s.accept_waveform(16000,x[j:j+1280])
                while model.is_ready(s):model.decode_stream(s)
            s.accept_waveform(16000,np.zeros(4800,dtype='float32'));s.input_finished()
            while model.is_ready(s):model.decode_stream(s)
            return tokens(model.get_result(s))
        s.accept_waveform(16000,x);model.decode_stream(s);return tokens(s.result.text)
    for snr in (None,10):
        result=collections.defaultdict(lambda:[0,0,0,0,[]]);agree=agreed_wrong=0
        for i,(x,ref) in enumerate(rows):
            x=x.copy()
            if snr is not None:
                noise=np.random.default_rng(762+i).normal(size=len(x)).astype('float32')
                x=np.clip(x+noise*np.sqrt(np.mean(x*x)/max(np.mean(noise*noise),1e-12))/10**(snr/20),-1,1)
            hyps=[]
            for name,model,online in [('zipformer',main,True),('moonshine',moon,False),('parakeet_600m_v3_int8',para,False)]:
                t=time.perf_counter();hyp=recognize(model,x,online);sec=time.perf_counter()-t;hyps.append(hyp)
                v=result[name];v[0]+=distance(ref,hyp);v[1]+=len(ref);v[2]+=int(not hyp);v[3]+=int(hyp==ref);v[4].append(sec)
            if hyps[0]==hyps[1]==hyps[2]:
                agree+=1;agreed_wrong+=hyps[0]!=ref
        for name,r in result.items():
            report.append(dict(experiment='learner_asr_v7_prompt_deviation',model=name,snr_db=snr,records=len(rows),speakers=len(speakers),reference_words=r[1],edits=r[0],prompt_deviation=r[0]/r[1],empty=r[2],exact_prompt=r[3],p95_compute_ms=float(np.percentile(r[4],95)*1000),scope='adult learner read-prompt comparison; not verbatim WER or correction accuracy',release_eligible=False))
        report.append(dict(experiment='learner_asr_v7_consensus',snr_db=snr,all_models_agree=agree,agreed_but_prompt_differs=agreed_wrong,scope='prompt deviation only; agreement cannot validate actual spoken words'))
    report.append(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);report=[];logging.disable(logging.CRITICAL);failed=False
    try:
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):run(a.work,report)
    except Exception as e:report.append(dict(status='FAILED_REDACTED',error_type=type(e).__name__,release_eligible=False));failed=True
    for r in report:print(json.dumps(r,allow_nan=False),flush=True)
    sys.exit(int(failed))
