"""V7 large bounded training: causal acoustic GRU; bilingual MASSIVE intent.
Public training/validation only, source-group separation for audio, official test untouched.
No raw data or personal identifiers in logs. No release.
"""
import argparse,collections,hashlib,io,json,math,pathlib,tempfile,time,os
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from v7_source_intake import checked,license_of,digest,SOURCE,CAP
from sklearn.metrics import classification_report,balanced_accuracy_score,confusion_matrix
REV='847083fbabb4fbcfae7fe71f24961acdb03de4e3'
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def shard_list(api):
    m=api.dataset_info(SOURCE,revision=REV,files_metadata=True)
    assert license_of(m)=='cc-by-4.0' and not m.private and not m.gated
    files={s.rfilename:s for s in m.siblings}
    for name in ('README.md','LICENSE'):
        assert name in files
    shards=sorted((s for s in m.siblings if s.rfilename.startswith('data/train-') and s.rfilename.endswith('.parquet') and s.lfs and isinstance(s.size,int) and 0<s.size<=CAP),key=lambda s:s.rfilename)
    assert len(shards)>=12
    return m,shards
def features(x,sr):
    from scipy.signal import resample_poly
    if sr!=16000:
        g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
    x=x[-128000:]
    x=np.pad(x,(128000-len(x),0)).reshape(80,1600)
    spec=np.abs(np.fft.rfft(x*np.hanning(1600),axis=1))**2
    bands=np.stack([np.log1p(spec[:,a:b].mean(1)) for a,b in zip(np.linspace(0,801,25,dtype=int)[:-1],np.linspace(0,801,25,dtype=int)[1:])],1)
    return np.c_[bands,np.log(np.sqrt(np.mean(x*x,axis=1))+1e-5),np.mean(np.abs(x)<.01,axis=1)].astype('float32')
def gather(work,n):
    import soundfile as sf
    api=HfApi(token=False);m,shards=shard_list(api)
    # Spread across the entire training pool, not consecutive first shards.
    select=[shards[i] for i in np.linspace(0,len(shards)-1,n,dtype=int)]
    assert len({s.rfilename for s in select})==n and sum(s.size for s in select)<=n*CAP
    X=[];Y=[];G=[];L=[];S=[];seen=set();ids=set();seconds=0.;counts=collections.Counter();bytes_read=0
    for k,s in enumerate(select):
        p=checked(SOURCE,REV,s,work);bytes_read+=s.size
        for batch in pq.ParquetFile(p).iter_batches(batch_size=16,columns=['audio','id','language','endpoint_bool','dataset','synthetic']):
            for r in batch.to_pylist():
                if r['language'] not in ('eng','tur') or r['endpoint_bool'] is None or not r['dataset'] or not r['id']:continue
                raw=r['audio']['bytes']
                if not raw:continue
                h=hashlib.sha256(raw).hexdigest()
                if h in seen or r['id'] in ids:continue
                try:x,sr=sf.read(io.BytesIO(raw),dtype='float32')
                except (RuntimeError,ValueError):continue
                if x.ndim==2:x=x.mean(1)
                if sr<=0 or len(x)<sr//4 or not np.isfinite(x).all():continue
                X.append(features(x,sr));Y.append(int(r['endpoint_bool']));G.append(str(r['dataset']));L.append(r['language']);S.append(bool(r['synthetic']))
                seen.add(h);ids.add(r['id']);seconds+=len(x)/sr;counts[r['language']]+=1
        # hf cache uses a symlink; remove resolved blob too; no persistent raw cache.
        target=p.resolve();p.unlink(missing_ok=True)
        if target!=p:target.unlink(missing_ok=True)
        emit(event='large_audio_progress',shards=k+1,bytes_read=bytes_read,records=len(Y))
    assert len(Y)>=3000 and len(set(G))>=6
    emit(event='large_audio_coverage',revision=REV,shards=n,bytes_read=bytes_read,records=len(Y),hours=seconds/3600,languages=dict(counts),source_groups=len(set(G)))
    return np.asarray(X),np.asarray(Y),np.asarray(G),np.asarray(L),np.asarray(S)
def train(work,n):
    import torch
    from torch import nn
    from sklearn.model_selection import GroupShuffleSplit
    torch.set_num_threads(2);torch.manual_seed(762);rng=np.random.default_rng(762)
    X,Y,G,L,S=gather(work,n)
    # Select split by counts/classes alone, never model results.
    for tr,rest in GroupShuffleSplit(n_splits=60,test_size=.4,random_state=762).split(X,Y,G):
        if len(set(Y[tr]))!=2 or len(tr)<1000:continue
        if len(set(G[rest]))<4:continue
        for a,b in GroupShuffleSplit(n_splits=30,test_size=.5,random_state=763).split(X[rest],Y[rest],G[rest]):
            ca,de=rest[a],rest[b]
            if min(len(ca),len(de))>=200 and len(set(Y[ca]))==len(set(Y[de]))==2:break
        else:continue
        break
    else:raise ValueError('insufficient source-disjoint cohorts')
    assert not (set(G[tr])&set(G[ca]) or set(G[tr])&set(G[de]) or set(G[ca])&set(G[de]))
    mu=X[tr].mean((0,1));std=X[tr].std((0,1)).clip(.001)
    X=(X-mu)/std
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.rnn=nn.GRU(26,48,batch_first=True);self.out=nn.Sequential(nn.Linear(48,32),nn.ReLU(),nn.Linear(32,1))
        def forward(self,x):
            z,_=self.rnn(x);return self.out(z[:,-1]).squeeze(-1)
    model=Net();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    w=float((Y[tr]==0).sum()/(Y[tr]==1).sum())
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w))
    def prob(ix):
        model.eval()
        with torch.no_grad():return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[j]))).numpy() for j in np.array_split(ix,max(1,math.ceil(len(ix)/128)))])
    for epoch in range(8):
        model.train();total=0.
        for batch in np.array_split(rng.permutation(tr),math.ceil(len(tr)/128)):
            opt.zero_grad();z=model(torch.from_numpy(X[batch]));v=loss(z,torch.from_numpy(Y[batch].astype('float32')));v.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();total+=float(v.detach())*len(batch)
        emit(event='gru_epoch',epoch=epoch+1,train_loss=total/len(tr),cal_balanced_accuracy=balanced_accuracy_score(Y[ca],prob(ca)>=.5))
    cp=prob(ca);dp=prob(de)
    # Prefer no premature response (false complete). Abstain if no threshold meets gate.
    def score(y,p,t):
        q=p>=t;tn,fp,fn,tp=confusion_matrix(y,q,labels=[0,1]).ravel()
        return dict(precision=float(tp/(tp+fp)) if tp+fp else 0.,recall=float(tp/(tp+fn)),false_complete=float(fp/(fp+tn)),balanced_accuracy=float(balanced_accuracy_score(y,q)),confusion=[[int(tn),int(fp)],[int(fn),int(tp)]])
    candidates=[(float(t),score(Y[ca],cp,t)) for t in np.arange(.5,1,.025)]
    ok=[(t,r) for t,r in candidates if r['precision']>=.95 and r['false_complete']<=.05 and r['recall']>=.5]
    t,cr=max(ok,key=lambda z:z[1]['recall']) if ok else (1.01,score(Y[ca],cp,1.01))
    dr=score(Y[de],dp,t)
    emit(experiment='v7_large_acoustic_gru',train_records=len(tr),cal_records=len(ca),dev_records=len(de),group_counts=[len(set(G[j])) for j in (tr,ca,de)],threshold=t,cal_gate=bool(ok),cal=cr,dev=dr,dev_at_half=score(Y[de],dp,.5),quality_gate_pass=bool(ok and dr['precision']>=.95 and dr['false_complete']<=.05 and dr['recall']>=.5),release_eligible=False,scope='train pool source-group holdout, no speaker IDs, no official test, binary only')
    # Retain no weights in public artifacts. Candidate promotion needs review.
def intent(work):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion,make_pipeline
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import f1_score,accuracy_score
    api=HfApi(token=False);repo='AmazonScience/massive';rev='39e67256d3a1ac6ddfd94b18fc3fca1cc440427e'
    m=api.dataset_info(repo,revision=rev,files_metadata=True)
    assert license_of(m)=='cc-by-4.0' and not m.private and not m.gated
    rows={s:[] for s in ('train','validation')}
    seen={s:set() for s in rows};ids={s:set() for s in rows};files={f.rfilename:f for f in m.siblings}
    for split in rows:
        for lang in ('en-US','tr-TR'):
            candidates=[f for f in m.siblings if (f.rfilename.startswith(lang+'/'+split+'/') or f.rfilename==lang+'/massive-'+split+'.parquet') and f.rfilename.endswith('.parquet') and isinstance(f.size,int) and 0<f.size<=64*1024**2]
            assert candidates,(lang,split)
            for f in candidates:
                p=checked(repo,rev,f,work)
                pf=pq.ParquetFile(p);assert {'utt','intent','id'}<=set(pf.schema_arrow.names)
                for batch in pf.iter_batches(batch_size=512,columns=['utt','intent','id']):
                    for r in batch.to_pylist():
                        text=r['utt'].strip();key=(lang,text.casefold())
                        if not text or key in seen[split] or (split=='validation' and (key in seen['train'] or str(r['id']) in ids['train'])):continue
                        seen[split].add(key);ids[split].add(str(r['id']));rows[split].append((text,str(r['intent']),lang))
    assert len(rows['train'])>=20000 and len(rows['validation'])>=3000 and not ids['train']&ids['validation']
    a,b=rows['train'],rows['validation'];X=[r[0] for r in a];Y=[r[1] for r in a]
    model=make_pipeline(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=150000))]),SGDClassifier(loss='log_loss',class_weight='balanced',max_iter=40,random_state=762))
    model.fit(X,Y);pred=model.predict([r[0] for r in b]);y=np.array([r[1] for r in b])
    emit(experiment='v7_massive_bilingual_intent',revision=rev,train=len(a),validation=len(b),classes=len(set(Y)),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro',zero_division=0),languages={l:dict(records=sum(r[2]==l for r in b),accuracy=float(np.mean(pred[np.array([r[2]==l for r in b])]==y[np.array([r[2]==l for r in b])]))) for l in ('en-US','tr-TR')},scope='general assistant intents, not Lena domain or multilabel, official test untouched',release_eligible=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('track',choices=['turn','intent']);a.add_argument('--shards',type=int,default=12);x=a.parse_args();assert 4<=x.shards<=24
    with tempfile.TemporaryDirectory() as w:
        if x.track=='turn':train(w,x.shards)
        else:intent(w)
