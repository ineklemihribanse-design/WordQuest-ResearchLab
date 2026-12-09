"""Team2: fit a lightweight endpoint decision head on public Smart Turn train.
Publisher test reused for development; no speaker metadata, no independent acceptance.
Only aggregate outputs; no audio, weights or identifiers exported.
"""
import argparse,hashlib,io,math,pathlib,time,os
import numpy as np
from voice_real_pilot import digest,license_is,out,counts
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from endpoint_voice_pilot import verified_file
import joblib
def extract(x,extractor,sessions):
    z=np.pad(x[-128000:],(max(0,128000-len(x)),0))[-128000:]
    f=extractor(z,sampling_rate=16000,return_tensors='np',padding='max_length',max_length=128000,truncation=True,do_normalize=True).input_features.astype('float32')
    probs=[float(s.run(None,{'input_features':f})[0].item()) for s in sessions]
    if not all(0<=p<=1 for p in probs):raise ValueError('invalid model probability')
    energy=np.sqrt(np.mean(x*x)+1e-10)
    tail=np.sqrt(np.mean(x[-min(len(x),3200):]**2)+1e-10)
    return np.array(probs+[math.log(energy),math.log(tail),math.log((tail+1e-6)/(energy+1e-6)),min(len(x)/16000,8)],dtype='float32')
def main(work):
    import pyarrow.parquet as pq,soundfile as sf,onnxruntime as ort
    from scipy.signal import resample_poly
    from huggingface_hub import HfApi
    from transformers import WhisperFeatureExtractor
    api=HfApi(token=False);m=api.model_info('pipecat-ai/smart-turn-v3',revision='f766f81d3cfdf7737ac64aad813d91bbfd56bf93',files_metadata=True)
    assert license_is(m.card_data.license,'bsd-2-clause')
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    sessions=[]
    for name in ('smart-turn-v3.1-cpu.onnx','smart-turn-v3.2-cpu.onnx'):
        p,sha=verified_file('pipecat-ai/smart-turn-v3',m,name,work);sessions.append(ort.InferenceSession(p,sess_options=options,providers=['CPUExecutionProvider']))
    extractor=WhisperFeatureExtractor(chunk_length=8);seen=set();ids=set()
    def collect(repo,revision,cap,shards):
        meta=api.dataset_info(repo,revision=revision,files_metadata=True);assert license_is(meta.card_data.license,'cc-by-4.0')
        names=sorted(s.rfilename for s in meta.siblings if s.rfilename.endswith('.parquet'))
        out(dict(event='turn_source',source=repo,revision=meta.sha,shards=len(names),cap=cap))
        rows=[];started=time.monotonic();counts_group={}
        for name in names[:shards]:
            p,sha=verified_file(repo,meta,name,work,True)
            for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['audio','language','endpoint_bool','synthetic','dataset','id']):
                for r in batch.to_pylist():
                    if r['language']!='eng' or r['synthetic'] is not False or not isinstance(r['endpoint_bool'],bool):continue
                    group=str(r['dataset']);label=int(r['endpoint_bool']);k=(group,label)
                    if counts_group.get(k,0)>=cap:continue
                    blob=r['audio']['bytes'];h=hashlib.sha256(blob).digest();ident=str(r['id'])
                    if h in seen or ident in ids:continue
                    x,sr=sf.read(io.BytesIO(blob),dtype='float32')
                    if x.ndim>1:x=x.mean(1)
                    if sr!=16000:
                        g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
                    if len(x)<1600 or not np.isfinite(x).all():continue
                    rows.append((extract(x.astype('float32'),extractor,sessions),label,group))
                    seen.add(h);ids.add(ident);counts_group[k]=counts_group.get(k,0)+1
                if len(rows)>=cap*4:break
            # Delete cached data file after its batches have been processed.
            pathlib.Path(p).unlink(missing_ok=True)
            out(dict(event='turn_features',records=len(rows),groups=len(set(r[2] for r in rows)),elapsed_s=time.monotonic()-started))
            if len(rows)>=cap*4:break
        return rows
    train=collect('pipecat-ai/smart-turn-data-v3.2-train','main',600,5)
    groups=sorted(set(r[2] for r in train))
    candidates=[]
    for g in groups:
        a=[r for r in train if r[2]!=g];b=[r for r in train if r[2]==g]
        if min(sum(r[1]==k for r in a) for k in (0,1))>=100 and min(sum(r[1]==k for r in b) for k in (0,1))>=50:candidates.append((g,a,b))
    if not candidates:raise ValueError('insufficient provenance groups for calibration')
    g,fit,cal=max(candidates,key=lambda z:min(len(z[1]),len(z[2])))
    dev=collect('pipecat-ai/smart-turn-data-v3.2-test','dfc179241fee65b0efe81ca37786f41ce26f38ec',250,4)
    if min(sum(r[1]==k for r in dev) for k in (0,1))<100:raise ValueError('insufficient development rows')
    def xy(rows):return np.stack([r[0] for r in rows]),np.array([r[1] for r in rows])
    x,y=xy(fit);c,d=xy(cal);e,f=xy(dev)
    out(dict(event='turn_training_coverage',fit=len(fit),cal=len(cal),dev=len(dev),fit_groups=len(set(r[2] for r in fit)),cal_groups=1,exact_id_hash_guard=True,scope='provenance-group calibration, no speaker identifiers; reused publisher test'))
    for name,cp,ep in [('v32',c[:,1],e[:,1]),('consensus',np.min(c[:,:2],axis=1),np.min(e[:,:2],axis=1))]:
        out(dict(experiment=name+'_fixed',threshold=.5,cal=counts(d,cp>.5),dev=counts(f,ep>.5)))
    for name,m in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=300,random_state=762))),('hist_gradient',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,l2_regularization=2,random_state=762))]:
        start=time.monotonic();m.fit(x,y);elapsed=time.monotonic()-start
        tmp=work/(name+'.tmp');joblib.dump(m,tmp);os.replace(tmp,work/(name+'.joblib'))
        cp=m.predict_proba(c)[:,1];ep=m.predict_proba(e)[:,1]
        grid=[(float(t),counts(d,cp>=t)) for t in np.arange(.3,.991,.01)]
        good=[(t,r) for t,r in grid if r['far'] is not None and r['far']<=.05 and r['tp']>=20]
        t,r=max(good or grid,key=lambda z:z[1]['f1'] or 0)
        out(dict(experiment='turn_head_'+name,fit_records=len(fit),train_s=elapsed,cal_gate=bool(good),threshold=t,cal=r,dev=counts(f,ep>=t),scope='development; no speaker-disjoint acceptance'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);main(a.work)
