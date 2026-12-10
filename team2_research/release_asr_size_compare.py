"""Matched bundled Moonshine vs pinned Zipformer: native read development only."""
import collections,gc,json,pathlib,tempfile,time
import numpy as np
import sherpa_onnx as so
from huggingface_hub import HfApi
from stream_scale import stream,decode,partition
from voice_real_pilot import tokens,distance,license_is
from model_upgrade_queue import verify_file
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def run(work):
    rows=[];seen=set();sp=collections.Counter()
    for name,pq in stream(work,4):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','text']):
            for row in batch.to_pylist():
                sid=str(row['speaker_id'])
                if partition(sid)!='dev' or sp[sid]>=24:continue
                d=decode(row);ref=tokens(row['text'])
                if d is None or not ref:continue
                x,h=d
                if h in seen:continue
                seen.add(h);sp[sid]+=1;rows.append((x,ref))
                if len(rows)>=160:break
            if len(rows)>=160:break
        if len(rows)>=160:break
    assert len(rows)>=96 and len(sp)>=4
    emit(event='matched_cohort',records=len(rows),speakers=len(sp),words=sum(len(r) for _,r in rows))
    api=HfApi(token=False);results={}
    for kind,repo,rev in [('moonshine','csukuangfj/sherpa-onnx-moonshine-tiny-en-int8','bf2b762c076d8ea61e2af0b3851c9564fb77552e'),('zipformer','csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26','672fbf1b30579d6585301139bb363f42a0ad4a24')]:
        meta=api.model_info(repo,revision=rev,files_metadata=True)
        assert meta.sha==rev and not meta.private and not meta.gated
        names=[s.rfilename for s in meta.siblings]
        if kind=='moonshine':
            assert 'Permission is hereby granted' in verify_file(api,repo,meta,'LICENSE',work,'model').read_text()
            fields=dict(preprocessor='preprocess.onnx',encoder='encode.int8.onnx',uncached_decoder='uncached_decode.int8.onnx',cached_decoder='cached_decode.int8.onnx',tokens='tokens.txt')
        else:
            assert license_is(meta.card_data.license,'apache-2.0')
            fields={'tokens':'tokens.txt'}
            for part in ('encoder','decoder','joiner'):
                cand=[n for n in names if pathlib.PurePosixPath(n).name.startswith(part+'-') and 'chunk-16-left-128' in n and n.endswith('.int8.onnx')]
                if not cand and part=='decoder':cand=[n for n in names if pathlib.PurePosixPath(n).name.startswith('decoder-') and 'chunk-16-left-128' in n and n.endswith('.onnx')]
                assert len(cand)==1
                fields[part]=cand[0]
        paths={k:verify_file(api,repo,meta,n,work,'model') for k,n in fields.items()}
        size=sum(p.stat().st_size for p in paths.values())
        f={k:str(p) for k,p in paths.items()}
        emit(event='asr_source',model=kind,revision=rev,model_bytes=size,files=fields)
        if kind=='moonshine':m=so.OfflineRecognizer.from_moonshine(**f,num_threads=2,provider='cpu')
        else:m=so.OnlineRecognizer.from_transducer(**f,num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',provider='cpu')
        stats={}
        for snr in (None,10,0):
            errors=words=empty=0;lat=[];seconds=0
            for i,(x,ref) in enumerate(rows):
                y=x.copy()
                if snr is not None:
                    n=np.random.default_rng(762+i).normal(size=len(x)).astype('float32')
                    y=np.clip(x+n*np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-12))/10**(snr/20),-1,1)
                t=time.perf_counter();s=m.create_stream()
                if kind=='moonshine':
                    s.accept_waveform(16000,y);m.decode_stream(s);hyp=tokens(s.result.text)
                else:
                    for j in range(0,len(y),1280):
                        s.accept_waveform(16000,y[j:j+1280])
                        while m.is_ready(s):m.decode_stream(s)
                    s.accept_waveform(16000,np.zeros(4800,dtype='float32'));s.input_finished()
                    while m.is_ready(s):m.decode_stream(s)
                    hyp=tokens(m.get_result(s))
                lat.append(time.perf_counter()-t);seconds+=len(y)/16000
                errors+=distance(ref,hyp);words+=len(ref);empty+=not hyp
            q=dict(wer=errors/words,words=words,errors=errors,empty=int(empty),rtf=sum(lat)/seconds,p95_ms=float(np.percentile(lat,95)*1000))
            stats[str(snr)]=q;emit(experiment='release_asr_matched',model=kind,snr_db=snr,model_bytes=size,**q,release_eligible=False)
        results[kind]=(size,stats);del m;gc.collect()
    a,x=results['moonshine'];b,y=results['zipformer']
    emit(experiment='release_asr_comparison',moonshine_bytes=a,zipformer_bytes=b,relative_size_reduction=1-b/a,wer_delta={k:y[k]['wer']-x[k]['wer'] for k in x},technical_candidate=bool(b<a and all(y[k]['wer']<=x[k]['wer']+.02 and y[k]['empty']<=x[k]['empty'] for k in x)),scope='native read development, simulated noise, CPU only; no Android integration or learner acceptance',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
