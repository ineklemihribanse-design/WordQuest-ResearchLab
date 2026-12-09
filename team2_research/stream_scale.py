"""Team2 bounded shard research: public LibriSpeech only, no raw/feature/model export.
Read one verified parquet at a time, decode small batches, transactional feature bank.
Native read speech; weak VAD region labels, never independent product validation.
"""
import argparse, hashlib, io, json, math, os, pathlib, sqlite3, time, unittest
import numpy as np
from voice_real_pilot import digest, tokens, distance, license_is, out
SOURCE='openslr/librispeech_asr'
REV='71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
VERSION='team2-region-v1'
SEED=762
def key(x):return hashlib.sha256(str(x).encode()).hexdigest()
def partition(speaker):
    n=int(key('wq-stream-v1:'+str(speaker))[:8],16)%100
    return 'fit' if n<70 else 'cal' if n<85 else 'dev'
def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));os.replace(tmp,path)
def stream(work,limit_shards):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi();meta=api.dataset_info(SOURCE,revision=REV,files_metadata=True)
    assert meta.sha==REV and license_is(meta.card_data.license,'cc-by-4.0')
    names=sorted(s.rfilename for s in meta.siblings if s.rfilename.startswith('clean/train.100/') and s.rfilename.endswith('.parquet'))
    if len(names)<2:raise ValueError('insufficient shard inventory')
    for name in names[:limit_shards]:
        spec=next(s for s in meta.siblings if s.rfilename==name)
        path=pathlib.Path(hf_hub_download(SOURCE,name,revision=REV,repo_type='dataset',local_dir=work/'download'))
        assert spec.lfs and digest(path)==spec.lfs.sha256
        out(dict(event='shard_verified',shard=name,sha256=spec.lfs.sha256,bytes=path.stat().st_size))
        try:
            yield name,pq.ParquetFile(path)
        finally:
            path.unlink(missing_ok=True)
def decode(row):
    import soundfile as sf
    raw=row['audio']['bytes'];x,sr=sf.read(io.BytesIO(raw),dtype='float32')
    if sr!=16000 or x.ndim!=1 or not 1<=len(x)/sr<=20 or not np.isfinite(x).all():return None
    return x,hashlib.sha256(raw).hexdigest()
def bank(work):
    db=sqlite3.connect(work/'features.sqlite')
    db.execute('pragma journal_mode=WAL')
    db.execute('create table if not exists meta (k text primary key,v text)')
    fingerprint=key(REV+VERSION+digest(__file__))
    old=db.execute("select v from meta where k='fingerprint'").fetchone()
    if old and old[0]!=fingerprint:raise ValueError('feature schema/source/code mismatch')
    db.execute("insert or ignore into meta values('fingerprint',?)",(fingerprint,))
    db.execute('create table if not exists records (audio_hash text primary key,recording_id text unique,speaker_id text,split text,samples int,features blob,labels blob,shard text)')
    db.execute('create table if not exists shards (name text primary key)')
    db.commit();return db
def features(x,session):
    import webrtcvad
    # 160ms grid; positive clip interiors weakly labelled, outer negative padding known.
    n=len(x)//2560*2560
    if n<2560:return None
    x=x[:n];rng=np.random.default_rng(int(hashlib.sha256(x.tobytes()).hexdigest()[:8],16))
    allx=[];ally=[]
    for snr in (None,0,10):
        y=np.pad(x,(10240,10240))
        if snr is not None:
            noise=rng.normal(size=len(y)).astype('float32')
            y+=noise*np.sqrt(np.mean(x*x)/max(np.mean(noise*noise),1e-12))/10**(snr/20)
        y=np.clip(y,-1,1).astype('float32')
        w=webrtcvad.Vad(2)
        wp=np.array([w.is_speech(np.clip(y[i:i+320]*32768,-32768,32767).astype('<i2').tobytes(),16000) for i in range(0,len(y),320)]).reshape(-1,8).mean(1)
        state=np.zeros((2,1,128),dtype='float32');context=np.zeros(64,dtype='float32');sp=[]
        for i in range(0,len(y),512):
            frame=y[i:i+512];prob,state=session.run(None,{'input':np.concatenate((context,frame))[None,:],'state':state,'sr':np.array(16000,dtype='int64')})
            sp.append(float(prob.item()));context=frame[-64:]
        sp=np.array(sp).reshape(-1,5).mean(1)
        rms=np.log10(np.sqrt(np.mean(y.reshape(-1,2560)**2,axis=1))+1e-6)
        f=np.column_stack((wp,sp,np.r_[0,wp[:-1]],np.r_[0,sp[:-1]],rms)).astype('<f4')
        labels=np.r_[np.zeros(2),np.full(2,-1),np.ones(n//2560),np.full(2,-1),np.zeros(2)]
        mask=labels>=0;allx.append(f[mask]);ally.append(labels[mask].astype('u1'))
    return np.concatenate(allx),np.concatenate(ally)
def blocks(db,split,limit=None,offset=0):
    q='select features,labels from records where split=? order by audio_hash'
    if limit is not None:q+=' limit '+str(int(limit))+' offset '+str(int(offset))
    cursor=db.execute(q,(split,))
    while True:
        rows=cursor.fetchmany(32)
        if not rows:break
        yield np.concatenate([np.frombuffer(f,dtype='<f4').reshape(-1,5) for f,_ in rows]),np.concatenate([np.frombuffer(y,dtype='u1') for _,y in rows])
def coverage(db):
    return {s:dict(records=n,speakers=k,hours=h/57600000) for s,n,k,h in db.execute('select split,count(*),count(distinct speaker_id),sum(samples) from records group by split')}
def metrics(model,db,split,t,kind='model'):
    tp=fp=fn=tn=0
    for x,y in blocks(db,split):
        p=model.predict_proba(x)[:,1]>=t if kind=='model' else (x[:,0 if kind=='webrtc' else 1]>=t)
        y=y.astype(bool);tp+=int((y&p).sum());fp+=int((~y&p).sum());fn+=int((y&~p).sum());tn+=int((~y&~p).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,far=fp/(fp+tn) if fp+tn else None)
def vad(work,shards):
    import onnxruntime as ort
    from sklearn.linear_model import SGDClassifier
    from voice_real_pilot import download
    start=time.monotonic();db=bank(work);p=work/'silero.onnx'
    if not p.exists():download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',p)
    assert digest(p)=='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider'])
    caps={'fit':4096,'cal':768,'dev':768};counts={s:coverage(db).get(s,{}).get('records',0) for s in caps}
    for name,pq in stream(work,shards):
        if db.execute('select 1 from shards where name=?',(name,)).fetchone():continue
        for batch in pq.iter_batches(batch_size=8,columns=['audio','text','speaker_id','id']):
            with db:
                for row in batch.to_pylist():
                    speaker=str(row['speaker_id']);split=partition(speaker)
                    if counts[split]>=caps[split]:continue
                    result=decode(row)
                    if result is None:continue
                    x,h=result
                    old=db.execute('select split from records where audio_hash=? or recording_id=?',(h,str(row['id']))).fetchone()
                    if old:
                        if old[0]!=split:raise ValueError('recording/hash split leakage')
                        continue
                    f,y=features(x,session)
                    db.execute('insert into records values(?,?,?,?,?,?,?,?)',(h,str(row['id']),speaker,split,len(x),f.tobytes(),y.tobytes(),name));counts[split]+=1
            if all(counts[s]>=caps[s] for s in caps):break
        with db:db.execute('insert into shards values(?)',(name,))
        out(dict(event='feature_checkpoint',coverage=coverage(db),elapsed_s=time.monotonic()-start))
        if all(counts[s]>=caps[s] for s in caps):break
    cov=coverage(db)
    if any(cov.get(s,{}).get('speakers',0)<3 for s in caps):raise ValueError('insufficient disjoint speakers')
    assert not db.execute('select speaker_id from records group by speaker_id having count(distinct split)>1').fetchone()
    import joblib
    checkpoint=work/'training-local.joblib'
    # Bind local checkpoint to exact completed feature inventory, not just row count.
    inventory=hashlib.sha256()
    for (ah,) in db.execute('select audio_hash from records order by audio_hash'):inventory.update(ah.encode())
    bank_id=inventory.hexdigest();done=0
    m=SGDClassifier(loss='log_loss',random_state=SEED,alpha=.001)
    if checkpoint.exists():
        state=joblib.load(checkpoint) # trusted local file only; never download or publish
        if state['bank_id']!=bank_id:raise ValueError('checkpoint feature bank changed')
        m,done=state['model'],state['done']
    for size in (512,2048,4096):
        if cov['fit']['records']<size:continue
        if size<=done:continue
        t0=time.monotonic()
        for x,y in blocks(db,'fit',size-done,done):m.partial_fit(x,y,classes=np.array([0,1]))
        done=size
        temp=checkpoint.with_suffix('.tmp');joblib.dump(dict(bank_id=bank_id,model=m,done=done),temp);os.replace(temp,checkpoint)
        choices=[(t,metrics(m,db,'cal',t)) for t in (.3,.5,.7,.85,.95)]
        good=[(t,r) for t,r in choices if r['far']<=.05]
        t,r=max(good or choices,key=lambda z:z[1]['f1'] or 0)
        # Only aggregate coefficients, no per-record features; local resume/report state.
        atomic(work/('model-'+str(size)+'.json'),dict(coef=m.coef_.tolist(),intercept=m.intercept_.tolist(),threshold=t,revision=REV,fit_records=size,cal=r))
        out(dict(experiment='incremental_vad',fit_records=size,train_s=time.monotonic()-t0,threshold=t,cal_gate=bool(good),cal=r,dev=metrics(m,db,'dev',t),coverage=cov,scope='weak read-region labels, synthetic noise; development only'))
    for kind in ('webrtc','silero'):
        options=[(t,metrics(None,db,'cal',t,kind)) for t in (.2,.3,.5,.7,.9)]
        good=[(t,r) for t,r in options if r['far']<=.05]
        t,r=max(good or options,key=lambda z:z[1]['f1'] or 0)
        out(dict(experiment='scaled_'+kind,threshold=t,cal_gate=bool(good),cal=r,dev=metrics(None,db,'dev',t,kind),coverage=cov))
    db.close()
def asr(work,shards):
    from faster_whisper import WhisperModel
    from huggingface_hub import HfApi,snapshot_download
    repo='Systran/faster-whisper-base.en';rev='3d3d5dee26484f91867d81cb899cfcf72b96be6c'
    meta=HfApi().model_info(repo,revision=rev,files_metadata=True);assert license_is(meta.card_data.license,'mit')
    folder=snapshot_download(repo,revision=rev,allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.*','preprocessor_config.json'],cache_dir=work/'model')
    spec=next(s for s in meta.siblings if s.rfilename=='model.bin');assert digest(pathlib.Path(folder)/'model.bin')==spec.lfs.sha256
    model=WhisperModel(folder,device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
    db=sqlite3.connect(work/'asr.sqlite');db.execute('create table if not exists results (audio_hash text primary key,recording_id text unique,speaker text,split text,samples int,words int,errors int,seconds real,empty int)')
    start=time.monotonic()
    for name,pq in stream(work,shards):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','text','speaker_id','id']):
            with db:
                for row in batch.to_pylist():
                    speaker=str(row['speaker_id']);split=partition(speaker)
                    if split=='fit':continue
                    if db.execute('select count(*) from results where split=?',(split,)).fetchone()[0]>=512:continue
                    if db.execute('select count(*) from results where speaker=?',(speaker,)).fetchone()[0]>=40:continue
                    ref=tokens(row['text'])
                    if not ref:continue
                    result=decode(row)
                    if result is None:continue
                    x,h=result
                    old=db.execute('select split from results where audio_hash=? or recording_id=?',(h,str(row['id']))).fetchone()
                    if old:
                        if old[0]!=split:raise ValueError('ASR split leakage')
                        continue
                    t=time.perf_counter();seg,_=model.transcribe(x,language='en',beam_size=1,condition_on_previous_text=False,temperature=0.0,vad_filter=True)
                    hyp=tokens(' '.join(s.text for s in seg));elapsed=time.perf_counter()-t
                    db.execute('insert into results values(?,?,?,?,?,?,?,?,?)',(h,str(row['id']),speaker,split,len(x),len(ref),distance(ref,hyp),elapsed,int(not hyp)))
            if db.execute('select count(*) from results').fetchone()[0]>=1024:break
        out(dict(event='asr_checkpoint',records=db.execute('select count(*) from results').fetchone()[0],elapsed_s=time.monotonic()-start))
        if db.execute('select count(*) from results').fetchone()[0]>=1024:break
    for s,n,k,samples,w,e,sec,empty in db.execute('select split,count(*),count(distinct speaker),sum(samples),sum(words),sum(errors),sum(seconds),sum(empty) from results group by split'):
        ts=[r[0] for r in db.execute('select seconds from results where split=?',(s,))]
        out(dict(experiment='scaled_asr',split=s,records=n,speakers=k,hours=samples/57600000,words=w,errors=e,wer=e/w,rtf=sec/(samples/16000),p95_ms=float(np.percentile(ts,95)*1000),empty=empty,model_revision=rev,scope='native read development, not L2; no ASR training'))
    db.close()
class Tests(unittest.TestCase):
    def test_partition(self):self.assertEqual(partition('123'),partition('123'))
    def test_split_names(self):self.assertEqual(set(partition(i) for i in range(1000)),{'fit','cal','dev'})
def main():
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['vad','asr'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--shards',type=int,default=5);a=p.parse_args()
    if not 1<=a.shards<=10:raise ValueError('bounded shard count')
    a.work.mkdir(parents=True,exist_ok=True)
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    start=time.monotonic();out(dict(status='START',track=a.track,revision=REV,script_sha256=digest(__file__),release_eligible=False))
    globals()[a.track](a.work,a.shards)
    out(dict(status='EXECUTION_COMPLETE',track=a.track,elapsed_s=time.monotonic()-start,release_eligible=False))
if __name__=='__main__':main()
