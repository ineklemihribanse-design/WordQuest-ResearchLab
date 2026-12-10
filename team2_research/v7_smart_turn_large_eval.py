"""Frozen Smart Turn v3.1 official test screening. No training or tuning."""
import collections,hashlib,io,json,math,pathlib,tempfile,time
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.metrics import classification_report,balanced_accuracy_score,confusion_matrix
from transformers import WhisperFeatureExtractor
from huggingface_hub import HfApi,hf_hub_download
from v7_source_intake import checked,license_of,digest,CAP
MODEL='pipecat-ai/smart-turn-v3'
MREV='f766f81d3cfdf7737ac64aad813d91bbfd56bf93'
DATA='pipecat-ai/smart-turn-data-v3.1-test'
DREV='22b4ec796d222da74beac14245603fba7653ac3f'
def run(work):
    api=HfApi(token=False)
    m=api.model_info(MODEL,revision=MREV,files_metadata=True)
    d=api.dataset_info(DATA,revision=DREV,files_metadata=True)
    assert license_of(m)=='bsd-2-clause' and license_of(d)=='cc-by-4.0' and not (m.private or m.gated or d.private or d.gated)
    f=next(s for s in m.siblings if s.rfilename=='smart-turn-v3.1-cpu.onnx')
    assert f.lfs and 0<f.size<50*1024**2
    model=pathlib.Path(hf_hub_download(MODEL,f.rfilename,revision=MREV,token=False,cache_dir=work))
    assert model.stat().st_size==f.size and digest(model)==f.lfs.sha256
    fs=sorted((s for s in d.siblings if s.rfilename.startswith('data/train-') and s.rfilename.endswith('.parquet') and s.lfs and isinstance(s.size,int) and 0<s.size<=CAP),key=lambda s:s.rfilename)
    assert fs,'no bounded official test shard'
    so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),sess_options=so,providers=['CPUExecutionProvider'])
    fe=WhisperFeatureExtractor(chunk_length=8)
    truth=[];pred=[];probs=[];lat=[];groups=collections.defaultdict(list);seen=set()
    for shard in fs:
        before=len(truth)
        p=checked(DATA,DREV,shard,work)
        for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['audio','language','endpoint_bool','dataset','synthetic']):
            for r in batch.to_pylist():
                if r['language']!='eng' or r['endpoint_bool'] is None:continue
                raw=r['audio']['bytes']
                if not raw:continue
                h=hashlib.sha256(raw).hexdigest()
                if h in seen:continue
                seen.add(h)
                try:x,sr=sf.read(io.BytesIO(raw),dtype='float32')
                except (RuntimeError,ValueError):continue
                if x.ndim==2:x=x.mean(axis=1)
                if sr<=0 or len(x)==0 or not np.isfinite(x).all():continue
                if sr!=16000:
                    g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
                x=x[-128000:];x=np.pad(x,(128000-len(x),0))
                t=time.perf_counter()
                z=fe(x,sampling_rate=16000,return_tensors='np',padding='max_length',max_length=128000,truncation=True,do_normalize=True).input_features.astype('float32')
                prob=float(np.asarray(sess.run(None,{'input_features':z})[0]).reshape(-1)[0]);assert 0<=prob<=1
                y=int(r['endpoint_bool']);q=int(prob>.5);truth.append(y);pred.append(q);probs.append(prob);lat.append((time.perf_counter()-t)*1000);groups[str(r['synthetic'])].append((y,q))
                if len(truth)-before>=300:break
            if len(truth)-before>=300:break
        blob=p.resolve();p.unlink(missing_ok=True)
        if blob!=p:blob.unlink(missing_ok=True)
        print(json.dumps(dict(event='frozen_shard',records=len(truth)-before,total=len(truth))),flush=True)
    assert len(truth)>=600 and len(set(truth))==2,'insufficient English class coverage'
    print(json.dumps(dict(experiment='v7_frozen_smart_turn_v31_large',model_revision=MREV,data_revision=DREV,shards=len(fs),records=len(truth),balanced_accuracy=balanced_accuracy_score(truth,pred),metrics=classification_report(truth,pred,output_dict=True,zero_division=0),confusion=confusion_matrix(truth,pred,labels=[0,1]).tolist(),brier=float(np.mean((np.asarray(probs)-truth)**2)),p95_ms=float(np.percentile(lat,95)),synthetic_strata={k:dict(n=len(v),accuracy=sum(a==b for a,b in v)/len(v)) for k,v in groups.items()},threshold=.5,scope='frozen binary official test screening; not independent new learner data or four-state acceptance')),flush=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
