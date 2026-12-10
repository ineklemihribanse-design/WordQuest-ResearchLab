"""V7 bounded public-source intake and source-group holdout pilot.
No private inputs in public jobs; no sealed tests used for fit; no release.
"""
import argparse,contextlib,hashlib,io,json,logging,os,pathlib,tempfile
TARGET='ineklemihribanse-design/SpeechLab-Data'
SOURCE='pipecat-ai/smart-turn-data-v3.1-train'
PREFIX='team2_public_sources/v7'
CAP=512*1024**2
SOURCES=[
(SOURCE,'dataset','cc-by-4.0','train pilot, bounded mirror'),
('pipecat-ai/smart-turn-data-v3.1-test','dataset','cc-by-4.0','sealed evaluation only'),
('ASLP-lab/Easy-Turn-Trainset','dataset','apache-2.0','hold raw mirror until component rights review; large archives'),
('ASLP-lab/Easy-Turn-Testset','dataset','apache-2.0','sealed; review Emilia and recording provenance'),
('ASLP-lab/Easy-Turn','model','apache-2.0','four-state inference candidate'),
('pipecat-ai/smart-turn-v3','model','bsd-2-clause','binary endpoint inference candidate'),
('edinburghcstr/edacc','dataset','cc-by-sa-4.0','external evaluation only; share-alike and source review'),
('nyralabs/disfluency_speech_english','dataset','apache-2.0','evaluation candidate; Switchboard-derived text rights review'),
('amaai-lab/DisfluencySpeech','dataset','apache-2.0','upstream rights review'),
('nvidia/parakeet-tdt-0.6b-v3','model','cc-by-4.0','frozen ASR candidate')]
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def license_of(m):
    v=getattr(m.card_data,'license',None)
    return v if isinstance(v,str) else v[0] if isinstance(v,list) and len(v)==1 else None
def get(api,repo,kind,revision=None):
    method=api.dataset_info if kind=='dataset' else api.model_info
    return method(repo,revision=revision,files_metadata=True)
def checked(repo,rev,s,work):
    from huggingface_hub import hf_hub_download
    p=pathlib.Path(hf_hub_download(repo,s.rfilename,repo_type='dataset',revision=rev,token=False,cache_dir=work))
    if p.stat().st_size!=s.size:raise ValueError('size mismatch')
    if s.lfs:
        if digest(p)!=s.lfs.sha256:raise ValueError('LFS mismatch')
    else:
        b=p.read_bytes()
        if hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()!=s.blob_id:raise ValueError('blob mismatch')
    return p
def intake(work,revision=None):
    from huggingface_hub import HfApi
    api=HfApi(token=False)
    m=get(api,SOURCE,'dataset',revision)
    if m.private or m.gated or license_of(m)!='cc-by-4.0':raise ValueError('source approval failed')
    files={s.rfilename:s for s in m.siblings}
    selected='data/train-00000-of-00077.parquet'
    s=files[selected]
    if not s.lfs or not isinstance(s.size,int) or not 0<s.size<=CAP:raise ValueError('shard budget')
    card=checked(SOURCE,m.sha,files['README.md'],work)
    lic=checked(SOURCE,m.sha,files['LICENSE'],work)
    if 'Creative Commons Attribution 4.0 International' not in card.read_text() or 'Attribution 4.0 International' not in lic.read_text():raise ValueError('license text')
    return m,s,card,lic
def catalog(work,output):
    from huggingface_hub import HfApi
    api=HfApi(token=False);records=[]
    for repo,kind,expected,scope in SOURCES:
        try:
            m=get(api,repo,kind)
            records.append(dict(repo=repo,kind=kind,revision=m.sha,license=license_of(m),expected=expected,scope=scope,public=not m.private and not m.gated,status='metadata_match' if license_of(m)==expected and not m.private and not m.gated else 'review_required'))
        except Exception as e:records.append(dict(repo=repo,status='unavailable',error=type(e).__name__,scope=scope))
    records.extend([dict(repo='https://realec.org/',status='manual_review',scope='CC BY-SA 4.0; annotated learner essays; obtain permitted export'),dict(repo='RoCS-Turn',status='manual_review',scope='verify paper/code/weights and source rights')])
    m,s,_,_=intake(work)
    data=dict(sources=records,pilot_revision=m.sha,pilot_file=s.rfilename,pilot_bytes=s.size)
    print(json.dumps(data,sort_keys=True),flush=True)
    with open(output,'a') as f:f.write('revision='+m.sha+'\n')
def mirror(work,revision,result):
    from huggingface_hub import HfApi,CommitOperationAdd
    token=os.environ.pop('HF_TOKEN','').strip()
    if not token:raise ValueError('missing HF credential')
    m,s,card,lic=intake(work,revision)
    p=checked(SOURCE,m.sha,s,work)
    api=HfApi(token=token);info=api.dataset_info(TARGET,files_metadata=True)
    if not info.private:raise ValueError('target not private')
    root=PREFIX+'/smart-turn-v31/'+m.sha
    record=dict(source=SOURCE,revision=m.sha,source_file=s.rfilename,sha256=digest(p),bytes=s.size,license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',attribution='Pipecat team, Liva AI, Midcentury, MundoAI; Smart Turn v3.1 training dataset',modified=False,scope='one original train shard; no test, voice cloning or speaker identification')
    manifest=json.dumps(record,sort_keys=True,indent=2).encode()
    content={root+'/'+s.rfilename:p,root+'/README.md':card,root+'/LICENSE':lic,root+'/provenance.json':manifest}
    existing={x.rfilename:x for x in info.siblings};ops=[]
    def matches(x,v):
        if isinstance(v,bytes):return x.blob_id==hashlib.sha1(('blob '+str(len(v))+'\0').encode()+v).hexdigest()
        if x.lfs:return x.lfs.sha256==digest(v)
        b=v.read_bytes();return x.blob_id==hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
    for n,v in content.items():
        if n in existing:
            if not matches(existing[n],v):raise ValueError('existing content mismatch')
        else:ops.append(CommitOperationAdd(path_in_repo=n,path_or_fileobj=v if isinstance(v,bytes) else str(v)))
    if ops:api.create_commit(repo_id=TARGET,repo_type='dataset',operations=ops,commit_message='Append verified CC BY Smart Turn training shard and provenance',parent_commit=info.sha)
    after=api.dataset_info(TARGET,files_metadata=True)
    if not after.private:raise ValueError('target privacy changed')
    remote={x.rfilename:x for x in after.siblings}
    if not all(n in remote and matches(remote[n],v) for n,v in content.items()):raise ValueError('remote checksum mismatch')
    result.update(status='VERIFIED',bytes=s.size,revision=m.sha,files=len(content))
def pilot(work,revision):
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score,classification_report,confusion_matrix
    m,s,_,_=intake(work,revision);p=checked(SOURCE,m.sha,s,work)
    X=[];Y=[];G=[];seen=set()
    for batch in pq.ParquetFile(p).iter_batches(batch_size=16,columns=['audio','id','language','endpoint_bool','dataset']):
        for r in batch.to_pylist():
            if r['language']!='eng' or r['endpoint_bool'] is None or not r['dataset']:continue
            raw=r['audio']['bytes']
            if not raw:continue
            key=hashlib.sha256(raw).hexdigest()
            if key in seen:continue
            seen.add(key)
            try:x,sr=sf.read(io.BytesIO(raw),dtype='float32')
            except (RuntimeError,ValueError):continue
            if x.ndim==2:x=x.mean(axis=1)
            if sr<=0 or len(x)<sr//4 or not np.isfinite(x).all():continue
            features=[np.log1p(len(x)/sr)]
            for t in (.25,.5,1,2):
                a=x[-max(1,int(sr*t)):]
                features.extend([float(np.sqrt(np.mean(a*a))),float(np.mean(np.abs(a)<.01)),float(np.mean(np.abs(np.diff(a))>0.02)),float(np.max(np.abs(a)))])
            X.append(features);Y.append(int(r['endpoint_bool']));G.append(r['dataset'])
            if len(X)>=1200:break
        if len(X)>=1200:break
    X,Y,G=np.asarray(X),np.asarray(Y),np.asarray(G)
    if len(X)<100 or len(set(G))<3:raise ValueError('insufficient independent source groups')
    splits=GroupShuffleSplit(n_splits=20,test_size=.3,random_state=762)
    for tr,te in splits.split(X,Y,G):
        if len(set(Y[tr]))==len(set(Y[te]))==2 and len(te)>=30:break
    else:raise ValueError('insufficient class coverage')
    assert not set(G[tr])&set(G[te])
    clf=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=500,random_state=762))
    clf.fit(X[tr],Y[tr]);pred=clf.predict(X[te])
    print(json.dumps(dict(experiment='v7_endpoint_acoustic_baseline',source_revision=m.sha,train=len(tr),dev=len(te),train_groups=len(set(G[tr])),dev_groups=len(set(G[te])),balanced_accuracy=balanced_accuracy_score(Y[te],pred),metrics=classification_report(Y[te],pred,output_dict=True,zero_division=0),confusion=confusion_matrix(Y[te],pred,labels=[0,1]).tolist(),scope='train-shard source-group holdout; no speaker IDs; no sealed test or four-state claim')),flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument('track',choices=['catalog','mirror','pilot']);a.add_argument('--revision');a.add_argument('--output');args=a.parse_args()
    with tempfile.TemporaryDirectory() as w:
        if args.track=='catalog':catalog(w,args.output)
        elif args.track=='pilot':pilot(w,args.revision)
        else:
            logging.disable(logging.CRITICAL);result={}
            try:
                with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):mirror(w,args.revision,result)
            except Exception as e:
                print(json.dumps(dict(status='FAILED_REDACTED',error_type=type(e).__name__)),flush=True);raise SystemExit(1)
            print(json.dumps(result),flush=True)
if __name__=='__main__':main()
