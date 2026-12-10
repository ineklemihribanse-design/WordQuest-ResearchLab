"""Calibrate frozen Smart Turn 3.2 on pinned training pool only; source group holdout. No official test access."""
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
DATA='pipecat-ai/smart-turn-data-v3.2-train'
DREV='f8c95d284595defb6b88a715c356cbc5c31b7ad1'
def run(work):
    api=HfApi(token=False)
    m=api.model_info(MODEL,revision=MREV,files_metadata=True)
    d=api.dataset_info(DATA,revision=DREV,files_metadata=True)
    assert license_of(m)=='bsd-2-clause' and license_of(d)=='cc-by-4.0' and not (m.private or m.gated or d.private or d.gated)
    f=next(s for s in m.siblings if s.rfilename=='smart-turn-v3.2-cpu.onnx')
    assert f.lfs and 0<f.size<50*1024**2
    model=pathlib.Path(hf_hub_download(MODEL,f.rfilename,revision=MREV,token=False,cache_dir=work))
    assert model.stat().st_size==f.size and digest(model)==f.lfs.sha256
    fs=sorted((s for s in d.siblings if s.rfilename.startswith('data/train-') and s.rfilename.endswith('.parquet') and s.lfs and isinstance(s.size,int) and 0<s.size<=CAP),key=lambda s:s.rfilename)
    assert len(fs)>=8,'insufficient bounded training shards'
    fs=[fs[i] for i in np.linspace(0,len(fs)-1,8,dtype=int)]
    source=[];language=[];synthetic=[];ids=set()
    so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),sess_options=so,providers=['CPUExecutionProvider'])
    fe=WhisperFeatureExtractor(chunk_length=8)
    truth=[];pred=[];probs=[];lat=[];groups=collections.defaultdict(list);seen=set()
    for shard in fs:
        before=len(truth)
        p=checked(DATA,d.sha,shard,work)
        for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['audio','id','language','endpoint_bool','dataset','synthetic']):
            for r in batch.to_pylist():
                if r['language'] not in ('eng','tur') or r['endpoint_bool'] is None or not r['dataset'] or not r['id']:continue
                raw=r['audio']['bytes']
                if not raw:continue
                h=hashlib.sha256(raw).hexdigest()
                if h in seen or r['id'] in ids:continue
                seen.add(h);ids.add(r['id'])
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
                y=int(r['endpoint_bool']);q=int(prob>.5);truth.append(y);pred.append(q);probs.append(prob);lat.append((time.perf_counter()-t)*1000);groups[str(r['language'])+':'+str(r['synthetic'])].append((y,q));source.append(str(r['dataset']));language.append(str(r['language']));synthetic.append(bool(r['synthetic']))
                if len(truth)-before>=500:break
            if len(truth)-before>=500:break
        blob=p.resolve();p.unlink(missing_ok=True)
        if blob!=p:blob.unlink(missing_ok=True)
        print(json.dumps(dict(event='frozen_shard',records=len(truth)-before,total=len(truth))),flush=True)
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
    y,p,g,l,s=map(np.asarray,(truth,probs,source,language,synthetic))
    assert len(y)>=2000 and len(set(g))>=6 and len(set(y))==2
    # Select split by label coverage only, not model scores.
    for fit,rest in GroupShuffleSplit(n_splits=80,test_size=.5,random_state=762).split(p,y,g):
        if len(fit)<400 or len(set(y[fit]))!=2 or len(set(g[rest]))<4:continue
        for a,b in GroupShuffleSplit(n_splits=50,test_size=.5,random_state=763).split(p[rest],y[rest],g[rest]):
            cal,dev=rest[a],rest[b]
            if min(len(cal),len(dev))>=200 and len(set(y[cal]))==len(set(y[dev]))==2:break
        else:continue
        break
    else:raise ValueError('source holdout unavailable')
    assert not any(set(g[a])&set(g[b]) for a,b in ((fit,cal),(fit,dev),(cal,dev)))
    def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
    emit(event='calibration_cohort',revision=d.sha,model_revision=MREV,records=[len(fit),len(cal),len(dev)],source_groups=[len(set(g[i])) for i in (fit,cal,dev)],languages=[dict(collections.Counter(l[i])) for i in (fit,cal,dev)],official_test_used=False)
    def metrics(y,p,t):
        tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
        return dict(records=len(y),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),false_complete=fp/max(1,fp+tn),balanced_accuracy=(tp/max(1,tp+fn)+tn/max(1,tn+fp))/2,brier=float(np.mean((p-y)**2)),confusion=[[tn,fp],[fn,tp]])
    x=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))).reshape(-1,1)
    lr=LogisticRegression(C=1,random_state=762).fit(x[fit],y[fit])
    iso=IsotonicRegression(out_of_bounds='clip').fit(p[fit],y[fit])
    variants={'raw':p,'platt':lr.predict_proba(x)[:,1],'isotonic':iso.predict(p)}
    candidates=[]
    for name,z in variants.items():
        for t in np.unique(np.r_[np.arange(.5,1,.005),.999,1.]):
            r=metrics(y[cal],z[cal],float(t))
            if r['precision']>=.95 and r['false_complete']<=.05 and r['recall']>=.5 and r['confusion'][1][1]>=30:
                candidates.append((name,float(t),r))
    # Select a single winner by calibration recall, then Brier and conservative threshold.
    name,t,cr=max(candidates,key=lambda v:(v[2]['recall'],-v[2]['brier'],v[1])) if candidates else ('raw',1.01,metrics(y[cal],p[cal],1.01))
    z=variants[name];dr=metrics(y[dev],z[dev],t)
    strata={}
    for lang in ('eng','tur'):
        for synth in (False,True):
            ix=(l[dev]==lang)&(s[dev]==synth)
            if ix.any():strata[lang+':'+str(synth)]=metrics(y[dev][ix],z[dev][ix],t)
    emit(experiment='v7_smart_turn_train_calibration',selected=name,threshold=t,cal=cr,dev=dr,raw_dev=metrics(y[dev],p[dev],.5),strata=strata,quality_gate_pass=bool(candidates and dr['precision']>=.95 and dr['recall']>=.5 and dr['false_complete']<=.05),scope='training-pool source holdout only, no speaker IDs, no new test, not a four-state or live timing model',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
