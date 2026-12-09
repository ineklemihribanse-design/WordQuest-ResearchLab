"""Public conversational ASR and temporal VAD development; no sealed test opened.
AMI segments have approximate region labels, not frame-accurate VAD gold.
VoxPopuli aligned parliamentary transcripts may contain omissions.
"""
import argparse,hashlib,io,math,pathlib,sqlite3,time,collections
import numpy as np
from voice_real_pilot import out,digest,tokens,distance,download
from stream_scale import features
def run(work,track):
    import pyarrow.parquet as pq,soundfile as sf,onnxruntime as ort
    from scipy.signal import resample_poly
    from huggingface_hub import HfApi,hf_hub_download,snapshot_download
    from faster_whisper import WhisperModel
    from sklearn.linear_model import SGDClassifier
    api=HfApi(token=False)
    repo,prefix,reference=('edinburghcstr/ami','ihm/train-','text') if track=='ami' else ('facebook/voxpopuli','en/train-','normalized_text')
    meta=api.dataset_info(repo,files_metadata=True);lic=getattr(meta.card_data,'license',None)
    license_set=set(lic if isinstance(lic,list) else [lic])
    if track=='ami':
        assert license_set=={'cc-by-4.0'},'AMI license mismatch'
    else:
        assert 'cc0-1.0' in license_set and license_set<={'cc0-1.0','other'},'VoxPopuli license mismatch'
        card=hf_hub_download(repo,'README.md',repo_type='dataset',revision=meta.sha,token=False,cache_dir=work)
        assert 'under CC0 license' in pathlib.Path(card).read_text(),'CC0 source statement missing'
    shards=sorted(s.rfilename for s in meta.siblings if s.rfilename.startswith(prefix) and s.rfilename.endswith('.parquet'))
    assert shards
    out(dict(event='source',repo=repo,revision=meta.sha,license=sorted(license_set),train_shards=len(shards),official_test_opened=False))
    silero=work/'silero.onnx';download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',silero)
    assert digest(silero)=='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(silero),sess_options=opt,providers=['CPUExecutionProvider'])
    db=sqlite3.connect(work/'bank.sqlite')
    db.execute('create table if not exists bank (h text primary key, speaker text, meeting text, split text, samples int, pcm blob, ref text, f blob, y blob)')
    counts=collections.Counter();speakers={};meetings={};seen=set();start=time.monotonic()
    cap={'fit':512,'cal':128,'dev':128}
    for name in shards[:6]:
        spec=next(s for s in meta.siblings if s.rfilename==name)
        p=pathlib.Path(hf_hub_download(repo,name,revision=meta.sha,repo_type='dataset',token=False,local_dir=work/'source'))
        assert spec.lfs and digest(p)==spec.lfs.sha256
        pf=pq.ParquetFile(p);columns=['audio','speaker_id',reference]+(['meeting_id'] if track=='ami' else [])
        assert set(columns)<=set(pf.schema_arrow.names)
        for batch in pf.iter_batches(batch_size=8,columns=columns):
            with db:
                for row in batch.to_pylist():
                    sid=str(row['speaker_id'] or '');mid=str(row.get('meeting_id') or '')
                    if not sid or (track=='ami' and not mid):continue
                    # Deterministic group assignment; reject a cross-group meeting/speaker edge.
                    group=mid if track=='ami' else sid
                    val=int(hashlib.sha256(('team2-v2:'+group).encode()).hexdigest()[:8],16)%100
                    split='fit' if val<65 else 'cal' if val<82 else 'dev'
                    if speakers.get(sid,split)!=split or (mid and meetings.get(mid,split)!=split):continue
                    if counts[split]>=cap[split]:continue
                    ref=' '.join(tokens(row[reference] or ''))
                    if not ref:continue
                    raw=row['audio']['bytes'];h=hashlib.sha256(raw).hexdigest()
                    if h in seen:continue
                    try:x,sr=sf.read(io.BytesIO(raw),dtype='float32')
                    except Exception:continue
                    if x.ndim>1:x=x.mean(1)
                    if sr!=16000:
                        g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
                    if not 1<=len(x)/16000<=15 or not np.isfinite(x).all() or x.std()<1e-4:continue
                    x=x.astype('<f4');f,y=features(x,session)
                    db.execute('insert into bank values(?,?,?,?,?,?,?,?,?)',(h,sid,mid,split,len(x),x.tobytes(),ref,f.tobytes(),y.tobytes()))
                    seen.add(h);speakers[sid]=split
                    if mid:meetings[mid]=split
                    counts[split]+=1
            if all(counts[s]>=cap[s] for s in cap):break
        p.unlink(missing_ok=True)
        out(dict(event='feature_checkpoint',counts=dict(counts),elapsed_s=time.monotonic()-start))
        if all(counts[s]>=cap[s] for s in cap):break
    cov={s:dict(records=n,speakers=k,hours=z/57600000) for s,n,k,z in db.execute('select split,count(*),count(distinct speaker),sum(samples) from bank group by split')}
    out(dict(event='coverage',coverage=cov))
    if any(cov.get(s,{}).get('speakers',0)<2 or counts[s]<32 for s in cap):raise ValueError('insufficient disjoint group coverage')
    assert not db.execute('select speaker from bank group by speaker having count(distinct split)>1').fetchone()
    assert not db.execute("select meeting from bank where meeting!='' group by meeting having count(distinct split)>1").fetchone()
    def rows(split):
        for f,y in db.execute('select f,y from bank where split=? order by h',(split,)):
            x=np.frombuffer(f,dtype='<f4').reshape(-1,5);y=np.frombuffer(y,dtype='u1')
            # Additional causal feature windows would cross noise-condition boundaries in
            # the legacy bank; do not construct these until per-condition offsets exist.
            yield x,y
    model=SGDClassifier(loss='log_loss',random_state=762,alpha=.001)
    t0=time.monotonic()
    for x,y in rows('fit'):model.partial_fit(x,y,classes=np.array([0,1]))
    training=time.monotonic()-t0
    def score(split,t,kind):
        tp=fp=fn=tn=0
        for x,y in rows(split):
            p=(model.predict_proba(x)[:,1] if kind=='hybrid' else x[:,int(kind=='silero')])>=t;y=y.astype(bool)
            tp+=int((p&y).sum());fp+=int((p&~y).sum());fn+=int((~p&y).sum());tn+=int((~p&~y).sum())
        return dict(tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),far=fp/(fp+tn))
    for kind in ('hybrid','silero','webrtc'):
        grid=[(t,score('cal',t,kind)) for t in (.2,.3,.5,.7,.85,.95)]
        ok=[(t,r) for t,r in grid if r['far']<=.05]
        t,r=max(ok or grid,key=lambda z:z[1]['f1'])
        out(dict(experiment='conversation_vad',source=track,model=kind,fit_records=counts['fit'] if kind=='hybrid' else 0,train_s=training if kind=='hybrid' else 0,cal_gate=bool(ok),threshold=t,cal=r,dev=score('dev',t,kind),scope='weak segment-region labels, synthetic additive noise; no true frame gold'))
    # Same exact held-out group for both frozen models; no ASR fitting.
    for repo,rev in [('Systran/faster-whisper-tiny.en','0d3d19a32d3338f10357c0889762bd8d64bbdeba'),('Systran/faster-whisper-base.en','3d3d5dee26484f91867d81cb899cfcf72b96be6c')]:
        meta=api.model_info(repo,revision=rev,files_metadata=True)
        assert getattr(meta.card_data,'license',None) in ('mit',['mit'])
        folder=snapshot_download(repo,revision=rev,token=False,cache_dir=work/'model',allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.*','preprocessor_config.json'])
        assert digest(pathlib.Path(folder)/'model.bin')==next(s.lfs.sha256 for s in meta.siblings if s.rfilename=='model.bin')
        m=WhisperModel(folder,device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
        errors=words=samples=n=empty=0;latency=[]
        for pcm,ref in db.execute("select pcm,ref from bank where split='dev' order by h"):
            x=np.frombuffer(pcm,dtype='<f4');start=time.perf_counter()
            seg,_=m.transcribe(x,language='en',beam_size=1,condition_on_previous_text=False,temperature=0.,vad_filter=True)
            hyp=tokens(' '.join(s.text for s in seg));latency.append(time.perf_counter()-start)
            target=tokens(ref);errors+=distance(target,hyp);words+=len(target);samples+=len(x);n+=1;empty+=not hyp
        out(dict(experiment='conversation_asr',source=track,model=repo,revision=rev,records=n,words=words,word_edits=errors,reference_wer=errors/words,rtf=sum(latency)/(samples/16000),p95_ms=float(np.percentile(latency,95)*1000),empty=int(empty),scope='dataset transcript deviation; not independent learner verbatim WER'))
        del m
    db.close();out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--track',choices=['ami','voxpopuli'],required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work,a.track)
