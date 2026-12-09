"""ESC-10 commercial subset: individual license allowlist and original blob checks.
Do not use the ESC-50 NC collection or vocal categories. Preserve attribution.
"""
import argparse,csv,hashlib,io,json,os,pathlib,re,urllib.request,collections
REV='33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
SOURCE='karolpiczak/ESC-50'
TARGET='ineklemihribanse-design/SpeechLab-Data'
CATEGORIES={'dog','rooster','rain','sea_waves','crackling_fire','clock_tick','helicopter','chainsaw'}
def read(url,limit):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'WordQuest-ResearchLab'}),timeout=60) as r:
        b=r.read(limit+1)
    assert len(b)<=limit
    return b
def blob(b):return hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
def collect(work):
    tree=json.loads(read('https://api.github.com/repos/'+SOURCE+'/git/trees/'+REV+'?recursive=1',8*1024**2))
    assert not tree.get('truncated')
    specs={r['path']:r for r in tree['tree'] if r['type']=='blob'}
    def fetch(name,limit=2*1024**2):
        b=read('https://raw.githubusercontent.com/'+SOURCE+'/'+REV+'/'+name,limit)
        assert blob(b)==specs[name]['sha'];return b
    license_text=fetch('LICENSE').decode();assert 'ESC-10 subset is licensed as a Creative Commons Attribution 3.0' in license_text
    source_csv=fetch('meta/esc50.csv').decode()
    licenses={}
    for line in license_text.splitlines():
        m=re.match(r'^- \[([^\]]+)\.ogg\]:.*\[(CC0|CC-BY)\]\s*$',line)
        if m:licenses[m.group(1)]=(m.group(2),line)
    rows=[]
    for r in csv.DictReader(io.StringIO(source_csv)):
        if r['esc10']!='True' or r['category'] not in CATEGORIES:continue
        key=r['filename'].rsplit('-',1)[0]
        if key not in licenses:continue
        lic,attribution=licenses[key];split='fit' if int(r['fold'])<=3 else 'cal' if int(r['fold'])==4 else 'dev'
        rows.append(dict(name=r['filename'],category=r['category'],split=split,source_id=r['src_file'],clip_license=lic,attribution=attribution))
    groups={}
    for r in rows:
        assert groups.setdefault(r['source_id'],r['split'])==r['split']
    assert all(sum(r['split']==s for r in rows)>=12 for s in ('fit','cal','dev'))
    out=[]
    for r in rows:
        b=fetch('audio/'+r['name']);p=work/r['name'];p.write_bytes(b);r['sha256']=hashlib.sha256(b).hexdigest();out.append((r,p))
    assert sum(p.stat().st_size for r,p in out)<=160*1024**2
    return out
def mirror(work):
    from huggingface_hub import HfApi,CommitOperationAdd
    import contextlib
    token=os.environ.pop('HF_TOKEN','').strip();assert token
    rows=collect(work);api=HfApi(token=token);info=api.dataset_info(TARGET,files_metadata=True);assert info.private
    root='team2_public_sources/v3/esc10/'+REV;existing={r.rfilename:r for r in info.siblings};ops=[]
    fit=[(r,p) for r,p in rows if r['split']=='fit']
    for r,p in fit:
        dest=root+'/audio/'+r['name']
        if dest in existing:
            spec=existing[dest];assert (spec.lfs.sha256==r['sha256'] if spec.lfs else spec.blob_id==blob(p.read_bytes()))
        else:ops.append(CommitOperationAdd(path_in_repo=dest,path_or_fileobj=str(p)))
    manifest=dict(source=SOURCE,revision=REV,license='CC BY 3.0 collection; CC0 or CC BY per original clip',license_url='https://creativecommons.org/licenses/by/3.0/',citation='Karol J. Piczak, ESC: Dataset for Environmental Sound Classification (2015)',source_license_url='https://github.com/'+SOURCE+'/blob/'+REV+'/LICENSE',modified=False,records=[r for r,p in fit])
    mp=root+'/provenance.json';b=json.dumps(manifest,indent=2,sort_keys=True).encode()
    if mp not in existing:ops.append(CommitOperationAdd(path_in_repo=mp,path_or_fileobj=b))
    if ops:api.create_commit(repo_id=TARGET,repo_type='dataset',operations=ops,commit_message='Append license-filtered ESC-10 training noise and attribution',parent_commit=info.sha,token=token)
    after=api.dataset_info(TARGET,files_metadata=True);assert after.private
    remote={x.rfilename:x for x in after.siblings}
    for r,p in fit:
        x=remote[root+'/audio/'+r['name']]
        assert (x.lfs.sha256==r['sha256'] if x.lfs else x.blob_id==blob(p.read_bytes()))
    assert mp in remote
    return dict(status='VERIFIED',fit_noise_files=len(fit),bytes=sum(p.stat().st_size for r,p in fit),license='CC BY 3.0; individual CC0/CC BY',source_revision=REV)
def train(work):
    import numpy as np,soundfile as sf,webrtcvad,onnxruntime as ort
    from scipy.signal import resample_poly
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from voice_real_pilot import out,download,digest,counts
    from stream_scale import stream,decode,partition
    files=collect(work);noise={s:[] for s in ('fit','cal','dev')}
    for r,p in files:
        x,sr=sf.read(p,dtype='float32')
        if x.ndim>1:x=x.mean(1)
        import math
        g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g).astype('float32')
        if len(x)>=16000 and np.isfinite(x).all() and np.std(x)>1e-5:noise[r['split']].append(x)
    p=work/'silero.onnx';download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',p)
    assert digest(p)=='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1;sess=ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider'])
    caps={'fit':320,'cal':80,'dev':80};coh={s:[] for s in caps};speakers={s:set() for s in caps};sp=collections.Counter();seen=set()
    def features(x,nz,seed,snr):
        rng=np.random.default_rng(seed);n=len(x)//512*512;x=x[:n];lead=int(rng.integers(12,36))*512;tail=int(rng.integers(12,36))*512
        y=np.pad(x,(lead,tail));z=np.resize(nz,len(y));z=np.roll(z,int(rng.integers(0,len(z))))
        y=np.clip(y+z*np.sqrt(np.mean(x*x)/max(np.mean(z*z),1e-12))/10**(snr/20),-1,1).astype('float32')
        state=np.zeros((2,1,128),dtype='float32');context=np.zeros(64,dtype='float32');v=[];w=webrtcvad.Vad(2);past=[];cursor=0
        for i in range(0,len(y),512):
            frame=y[i:i+512];prob,state=sess.run(None,{'input':np.concatenate((context,frame))[None,:],'state':state,'sr':np.array(16000,dtype='int64')});context=frame[-64:]
            while cursor+320<=i+512:
                past.append(float(w.is_speech(np.clip(y[cursor:cursor+320]*32768,-32768,32767).astype('<i2').tobytes(),16000)));cursor+=320
            v.append([float(prob.item()),float(np.mean(past[-4:])) if past else 0.,np.log10(np.sqrt(np.mean(frame*frame))+1e-6)])
        v=np.asarray(v);hist=np.vstack([np.zeros((3,3)),v]);f=np.column_stack([v,*[hist[3-k:3-k+len(v)] for k in (1,2,3)]])
        a=lead//512;b=a+n//512;y=np.zeros(len(v),dtype='u1');y[a:b]=1;mask=np.ones(len(v),bool)
        for i in (a,b):mask[max(0,i-4):min(len(v),i+4)]=False
        return f[mask],y[mask]
    for _,pq in stream(work,5):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for row in batch.to_pylist():
                sid=str(row['speaker_id']);s=partition(sid)
                if len(coh[s])>=caps[s] or sp[sid]>=caps[s]//8:continue
                d=decode(row)
                if d is None:continue
                x,h=d
                if h in seen:continue
                seed=int(h[:8],16);nz=noise[s][seed%len(noise[s])];snr=(0,5,10)[seed%3]
                coh[s].append(features(x,nz,seed,snr));sp[sid]+=1;seen.add(h);speakers[s].add(sid)
            if all(len(coh[s])>=caps[s] for s in caps):break
        if all(len(coh[s])>=caps[s] for s in caps):break
    assert all(len(coh[s])>=40 and len(speakers[s])>=4 for s in caps)
    def xy(s):return np.concatenate([a for a,b in coh[s]]),np.concatenate([b for a,b in coh[s]])
    x,y=xy('fit');c,d=xy('cal');e,f=xy('dev')
    out(dict(event='esc10_vad_coverage',records={s:len(v) for s,v in coh.items()},speakers={s:len(v) for s,v in speakers.items()},noise_files={s:len(v) for s,v in noise.items()},scope='real environmental noise mixed with real read speech; weak clip interior labels; source clip groups and speakers disjoint'))
    for name,model in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=200,class_weight='balanced',random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=762))]:
        model.fit(x,y);cp=model.predict_proba(c)[:,1];dp=model.predict_proba(e)[:,1]
        opts=[(float(t),counts(d,cp>=t)) for t in np.linspace(.1,.99,40)];ok=[(t,r) for t,r in opts if r['far']<=.02 and r['tp']>=20]
        t,r=max(ok or opts,key=lambda z:z[1]['f1'] or 0)
        out(dict(experiment='esc10_real_noise_'+name,fit_frames=len(y),threshold=t,cal_gate=bool(ok),cal=r,dev=counts(f,dp>=t),release_eligible=False))
    for name,i in [('silero',0),('webrtc',1)]:
        out(dict(experiment='esc10_real_noise_baseline',model=name,dev=counts(f,e[:,i]>=.5)))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['mirror','train'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.track=='mirror':
        import contextlib,logging
        logging.disable(logging.CRITICAL)
        try:
            with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):r=mirror(a.work)
        except Exception as e:print(json.dumps(dict(status='FAILED_REDACTED',error_type=type(e).__name__)));raise SystemExit(1)
        print(json.dumps(r),flush=True)
    else:train(a.work)
