"""Team2: use only SHA-verified public SpeechOcean762 TRAIN copy in owner's private HF dataset.
Original source OpenSLR 101, CC BY 4.0 (Zhang et al. 2021).
No raw records, features, weights, identifiers, paths, or credential in output.
Adult-only, official test unopened, reference deviation not actual transcript WER.
"""
import argparse,contextlib,hashlib,io,json,logging,math,os,pathlib,sqlite3,sys,time
TRAIN_SHA='b06fe00f49d2c02c7239677714c68502706e914e029bc01d8e8c6c52416326a7'
SILERO_SHA='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
REPO='ineklemihribanse-design/SpeechLab-Data'
def emit(row):
    print(json.dumps(row,allow_nan=False),flush=True)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def acquire(work):
    from huggingface_hub import HfApi,hf_hub_download
    token=os.environ.pop('HF_TOKEN','').strip()
    if not token:raise ValueError('credential missing')
    info=HfApi(token=token).dataset_info(REPO,files_metadata=True)
    matches=[s for s in info.siblings if s.rfilename.lower().endswith('.parquet') and s.lfs and s.lfs.sha256==TRAIN_SHA]
    if not matches:return None
    path=pathlib.Path(hf_hub_download(REPO,matches[0].rfilename,repo_type='dataset',revision=info.sha,token=token,local_dir=work/'source'))
    if digest(path)!=TRAIN_SHA:raise ValueError('checksum mismatch')
    return path
def run(work,report):
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import onnxruntime as ort
    from sklearn.linear_model import SGDClassifier
    from stream_scale import features,blocks,metrics,coverage,partition
    from voice_real_pilot import download,tokens,distance
    start=time.monotonic()
    path=acquire(work)
    if path is None:
        report.append(dict(status='BLOCKED_NO_VERIFIED_PUBLIC_TRAIN_MATCH',decoded=0));return False
    report.append(dict(status='OWNER_HF_TRAIN_SHA_VERIFIED',source='OpenSLR101',license='CC BY 4.0',official_test_opened=False,bytes=path.stat().st_size))
    p=pq.ParquetFile(path)
    assert {'speaker','age','audio','text'}<=set(p.schema_arrow.names)
    silero=work/'silero.onnx';download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',silero)
    assert digest(silero)==SILERO_SHA
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(silero),sess_options=opt,providers=['CPUExecutionProvider'])
    db=sqlite3.connect(work/'features.sqlite')
    db.execute('create table records (audio_hash text primary key,recording_id text unique,speaker_id text,split text,samples int,features blob,labels blob,shard text)')
    seen=0;eligible=0;excluded=0;duplicates=0
    for batch in p.iter_batches(batch_size=8,columns=['speaker','age','audio']):
        with db:
            for row in batch.to_pylist():
                seen+=1
                if not isinstance(row['age'],(float,int)) or row['age']<18:excluded+=1;continue
                speaker=str(row['speaker']);blob=row['audio']['bytes'];h=hashlib.sha256(blob).hexdigest()
                if db.execute('select 1 from records where audio_hash=?',(h,)).fetchone():duplicates+=1;continue
                x,sr=sf.read(io.BytesIO(blob),dtype='float32')
                if sr!=16000 or x.ndim!=1 or not 1<=len(x)/sr<=20 or not np.isfinite(x).all() or x.std()<1e-4:continue
                f,y=features(x,session);split=partition('so762:'+speaker)
                db.execute('insert into records values(?,?,?,?,?,?,?,?)',(h,h,speaker,split,len(x),f.tobytes(),y.tobytes(),'verified_train'))
                eligible+=1
    cov=coverage(db)
    report.append(dict(experiment='learner_feature_bank',scanned=seen,adult_usable=eligible,excluded_minor_or_unknown=excluded,duplicates=duplicates,coverage=cov,extract_s=time.monotonic()-start))
    if any(cov.get(s,{}).get('speakers',0)<3 for s in ('fit','cal','dev')):return False
    m=SGDClassifier(loss='log_loss',random_state=762,alpha=.001);done=0
    import joblib
    for cap in sorted(set(min(n,cov['fit']['records']) for n in (128,512,1024,4096))):
        t0=time.monotonic()
        for x,y in blocks(db,'fit',cap-done,done):m.partial_fit(x,y,classes=np.array([0,1]))
        done=cap
        temp=work/'checkpoint.tmp';joblib.dump(dict(model=m,done=done,source_sha=TRAIN_SHA),temp);os.replace(temp,work/'checkpoint.joblib')
        opts=[(t,metrics(m,db,'cal',t)) for t in (.3,.5,.7,.85,.95)]
        good=[(t,r) for t,r in opts if r['far'] is not None and r['far']<=.05]
        t,r=max(good or opts,key=lambda z:z[1]['f1'] or 0)
        report.append(dict(experiment='learner_incremental_vad',fit_records=cap,train_s=time.monotonic()-t0,cal_gate=bool(good),threshold=t,cal=r,dev=metrics(m,db,'dev',t),scope='weak read-region labels and synthetic noise; development only'))
    for kind in ('webrtc','silero'):
        opts=[(t,metrics(None,db,'cal',t,kind)) for t in (.2,.3,.5,.7,.9)]
        good=[(t,r) for t,r in opts if r['far'] is not None and r['far']<=.05]
        t,r=max(good or opts,key=lambda z:z[1]['f1'] or 0)
        report.append(dict(experiment='learner_'+kind,threshold=t,cal=r,dev=metrics(None,db,'dev',t,kind)))
    # Compare a nonlinear frame expert using the same speaker-disjoint feature bank.
    from sklearn.ensemble import HistGradientBoostingClassifier
    xfit=[];yfit=[]
    for i,(x,y) in enumerate(blocks(db,'fit')):
        if i>=32:break
        xfit.append(x);yfit.append(y)
    xfit=np.concatenate(xfit);yfit=np.concatenate(yfit)
    expert=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,l2_regularization=2,random_state=762)
    t0=time.monotonic();expert.fit(xfit,yfit);elapsed=time.monotonic()-t0
    opts=[(t,metrics(expert,db,'cal',t)) for t in (.3,.5,.7,.85,.95)]
    good=[(t,r) for t,r in opts if r['far'] is not None and r['far']<=.05]
    t,r=max(good or opts,key=lambda z:z[1]['f1'] or 0)
    report.append(dict(experiment='learner_nonlinear_vad',fit_frames=len(yfit),train_s=elapsed,cal_gate=bool(good),threshold=t,cal=r,dev=metrics(expert,db,'dev',t),scope='weak region development only'))
    # ASR inference only: reference prompt is not actual transcript. Dev speakers only.
    from huggingface_hub import HfApi,snapshot_download
    from faster_whisper import WhisperModel
    repo='Systran/faster-whisper-base.en';rev='3d3d5dee26484f91867d81cb899cfcf72b96be6c'
    info=HfApi(token=False).model_info(repo,revision=rev,files_metadata=True)
    modeldir=snapshot_download(repo,revision=rev,token=False,cache_dir=work/'model',allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.*','preprocessor_config.json'])
    assert digest(pathlib.Path(modeldir)/'model.bin')==next(s.lfs.sha256 for s in info.siblings if s.rfilename=='model.bin')
    model=WhisperModel(modeldir,device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
    scores=[];used=set();speakers=set();samples=0
    for batch in p.iter_batches(batch_size=8,columns=['speaker','age','audio','text']):
        for row in batch.to_pylist():
            if len(scores)>=384:break
            if not isinstance(row['age'],(float,int)) or row['age']<18:continue
            speaker=str(row['speaker']);blob=row['audio']['bytes'];h=hashlib.sha256(blob).hexdigest()
            if h in used or not db.execute("select 1 from records where audio_hash=? and split='dev'",(h,)).fetchone():continue
            ref=tokens(row['text'])
            if not ref:continue
            x,sr=sf.read(io.BytesIO(blob),dtype='float32')
            t=time.perf_counter();seg,_=model.transcribe(x,language='en',beam_size=1,condition_on_previous_text=False,temperature=0.,vad_filter=True)
            hyp=tokens(' '.join(s.text for s in seg));elapsed=time.perf_counter()-t
            scores.append((len(ref),distance(ref,hyp),elapsed,int(not hyp)));used.add(h);speakers.add(speaker);samples+=len(x)
        if len(scores)>=384:break
    if scores:
        w,e,sec,empty=np.array(scores).sum(0)
        report.append(dict(experiment='learner_asr_reference_deviation',records=len(scores),speakers=len(speakers),hours=samples/57600000,reference_words=int(w),word_edits=int(e),reference_deviation=float(e/w),rtf=float(sec/(samples/16000)),p95_ms=float(np.percentile([r[2] for r in scores],95)*1000),empty=int(empty),scope='prompt deviation NOT verbatim WER, no ASR training'))
    db.close();report.append(dict(status='COMPLETE_DEVELOPMENT_ONLY',elapsed_s=time.monotonic()-start,release_eligible=False));return True
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--work',type=pathlib.Path,required=True);args=parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True);report=[];logging.disable(logging.CRITICAL)
    try:
        # All third-party output is suppressed; only authored aggregate rows emitted.
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            ok=run(args.work,report)
    except Exception:
        report.append(dict(status='FAILED_REDACTED',release_eligible=False));ok=False
    for row in report:emit(row)
    sys.exit(0 if ok else 1)
