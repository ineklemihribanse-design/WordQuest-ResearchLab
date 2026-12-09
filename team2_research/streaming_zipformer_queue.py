"""Team2 frozen streaming Zipformer INT8 benchmark, fixed public development cohort.
No training, no native-device or independent learner acceptance claims.
"""
import argparse,hashlib,io,pathlib,time,collections
import numpy as np
from voice_real_pilot import out,digest,tokens,distance,license_is
from stream_scale import partition
def verify_file(api,repo,meta,name,work,kind):
    from huggingface_hub import hf_hub_download
    item=next(x for x in meta.siblings if x.rfilename==name)
    p=pathlib.Path(hf_hub_download(repo,name,repo_type=kind,revision=meta.sha,token=False,cache_dir=work))
    if item.lfs:assert digest(p)==item.lfs.sha256,'LFS checksum'
    else:
        b=p.read_bytes();assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==item.blob_id,'git blob checksum'
    return p
def run(work):
    import pyarrow.parquet as pq,soundfile as sf,sherpa_onnx
    from huggingface_hub import HfApi
    api=HfApi(token=False)
    source='openslr/librispeech_asr';rev='71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
    meta=api.dataset_info(source,revision=rev,files_metadata=True)
    assert license_is(meta.card_data.license,'cc-by-4.0')
    p=verify_file(api,source,meta,'clean/train.100/0000.parquet',work,'dataset')
    cohort=[];speaker_counts=collections.Counter();seen=set()
    for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['speaker_id','audio','text']):
        for row in batch.to_pylist():
            s=str(row['speaker_id'])
            if partition(s)!='dev' or speaker_counts[s]>=64:continue
            raw=row['audio']['bytes'];h=hashlib.sha256(raw).hexdigest()
            if h in seen:continue
            x,sr=sf.read(io.BytesIO(raw),dtype='float32')
            if sr!=16000 or x.ndim!=1 or not 1<=len(x)/sr<=15 or not np.isfinite(x).all():continue
            ref=tokens(row['text'])
            if not ref:continue
            cohort.append((x,ref));seen.add(h);speaker_counts[s]+=1
            if len(cohort)>=128:break
        if len(cohort)>=128:break
    assert len(cohort)>=64 and len(speaker_counts)>=2
    repo='csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26'
    m=api.model_info(repo,revision='main',files_metadata=True)
    assert license_is(m.card_data.license,'apache-2.0')
    names=[s.rfilename for s in m.siblings]
    f={}
    for part in ('encoder','decoder','joiner'):
        candidates=[n for n in names if pathlib.PurePosixPath(n).name.startswith(part+'-') and 'chunk-16-left-128' in n and n.endswith('.int8.onnx')]
        if not candidates and part=='decoder':candidates=[n for n in names if pathlib.PurePosixPath(n).name.startswith('decoder-') and n.endswith('.onnx') and 'chunk-16-left-128' in n]
        assert len(candidates)==1,(part,len(candidates))
        f[part]=str(verify_file(api,repo,m,candidates[0],work,'model'))
    f['tokens']=str(verify_file(api,repo,m,'tokens.txt',work,'model'))
    recognizer=sherpa_onnx.OnlineRecognizer.from_transducer(**f,num_threads=1,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',provider='cpu')
    out(dict(event='zipformer_cohort',records=len(cohort),speakers=len(speaker_counts),hours=sum(len(x) for x,_ in cohort)/57600000,source_revision=rev,model_revision=m.sha,model_bytes=sum(pathlib.Path(v).stat().st_size for v in f.values()),scope='native read development only; no official sealed split'))
    for packet_ms in (20,80,160):
        errors=words=empty=0;compute=[];first=[];audio_samples=0;changes=0
        for x,ref in cohort:
            stream=recognizer.create_stream();start=time.perf_counter();prev='';first_seen=False;packet=16*packet_ms
            for i in range(0,len(x),packet):
                stream.accept_waveform(16000,x[i:i+packet])
                while recognizer.is_ready(stream):recognizer.decode_stream(stream)
                text=recognizer.get_result(stream)
                if text!=prev:
                    changes+=1;prev=text
                if text.strip() and not first_seen:
                    first.append(min(i+packet,len(x))/16);first_seen=True
            stream.accept_waveform(16000,np.zeros(4800,dtype='float32'));stream.input_finished()
            while recognizer.is_ready(stream):recognizer.decode_stream(stream)
            hyp=tokens(recognizer.get_result(stream));compute.append(time.perf_counter()-start);audio_samples+=len(x);errors+=distance(ref,hyp);words+=len(ref);empty+=not hyp
        out(dict(experiment='streaming_zipformer',packet_ms=packet_ms,records=len(cohort),wer=errors/words,word_errors=errors,reference_words=words,rtf=sum(compute)/(audio_samples/16000),p95_compute_ms=float(np.percentile(compute,95)*1000),first_partial_audio_ms_p95=float(np.percentile(first,95)) if first else None,first_partial_count=len(first),partial_changes=changes,empty=empty,scope='simulated streaming input without real-time pacing; partial audio position not wall-clock device latency'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
