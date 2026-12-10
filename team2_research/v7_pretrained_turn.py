"""V7 pretrained acoustic encoders; frozen research only, no weights exported.
Train pool only. Source-disjoint calibration/dev, duplicate checks, missing auxiliary
labels masked. Encoders see the observed endpoint window; not streaming causal.
"""
import argparse,collections,hashlib,io,json,math,pathlib,tempfile
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi,hf_hub_download
from v7_source_intake import checked,license_of,digest
DATA='pipecat-ai/smart-turn-data-v3.2-train'
CAP=640*1024**2
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def model_file(repo,m,n,work):
    s=next(x for x in m.siblings if x.rfilename==n)
    assert isinstance(s.size,int) and 0<s.size<=650*1024**2
    p=pathlib.Path(hf_hub_download(repo,n,revision=m.sha,cache_dir=work,token=False))
    assert p.stat().st_size==s.size
    if s.lfs:assert digest(p)==s.lfs.sha256
    else:
        b=p.read_bytes();assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==s.blob_id
    return p
def encoder(api,track,work):
    import torch
    from transformers import AutoModel,AutoFeatureExtractor,WhisperModel,WhisperFeatureExtractor
    repo={'whisper':'openai/whisper-tiny','wavlm':'microsoft/wavlm-base-plus'}[track]
    m=api.model_info(repo,revision='98fd61b9c652129c839c0a25a05987d8f59256a4' if track=='wavlm' else None,files_metadata=True)
    assert not m.private and not m.gated
    if track=='whisper':assert license_of(m)=='apache-2.0'
    else:
        # Official model card links CC BY-SA 3.0. No release or model redistribution.
        card=model_file(repo,m,'README.md',work).read_text()
        assert license_of(m) in (None,'cc-by-sa-3.0') and 'microsoft/UniSpeech' in card
    paths={n:model_file(repo,m,n,work) for n in ('config.json','preprocessor_config.json','model.safetensors')}
    base=paths['config.json'].parent
    if track=='whisper':
        body=WhisperModel.from_pretrained(base,local_files_only=True,use_safetensors=True,trust_remote_code=False).encoder
        # Match the upstream Smart Turn 8s encoder window (400 encoder frames).
        original=body.embed_positions.weight.detach()[:400].clone()
        body.embed_positions.weight=torch.nn.Parameter(original,requires_grad=False)
        body.embed_positions.num_embeddings=400
        body.max_source_positions=400
        body.config.max_source_positions=400
        fe=WhisperFeatureExtractor(chunk_length=8)
        def encode(xs):
            f=fe(xs,sampling_rate=16000,return_tensors='pt',padding='max_length',max_length=128000,truncation=True,do_normalize=True).input_features
            return body(f).last_hidden_state
    else:
        body=AutoModel.from_pretrained(base,local_files_only=True,use_safetensors=True,trust_remote_code=False)
        fe=AutoFeatureExtractor.from_pretrained(base,local_files_only=True,trust_remote_code=False)
        def encode(xs):
            f=fe(xs,sampling_rate=16000,return_tensors='pt',padding=True)
            return body(**f).last_hidden_state
    body.eval()
    emit(event='pretrained_encoder',track=track,model=repo,revision=m.sha,license='apache-2.0' if track=='whisper' else 'CC BY-SA 3.0 research only')
    def get(xs):
        with torch.inference_mode():
            h=encode(xs)
            # Compress temporal sequence to 16 bins, preserving order.
            return torch.nn.functional.adaptive_avg_pool1d(h.transpose(1,2),16).transpose(1,2).numpy().astype('float32')
    return get
def gather(api,work,extract,n,per):
    import soundfile as sf
    from scipy.signal import resample_poly
    m=api.dataset_info(DATA,files_metadata=True)
    assert license_of(m)=='cc-by-4.0' and not m.private and not m.gated
    fs={s.rfilename:s for s in m.siblings}
    card=checked(DATA,m.sha,fs['README.md'],work).read_text()
    lic=checked(DATA,m.sha,fs['LICENSE'],work).read_text()
    assert 'Creative Commons Attribution 4.0 International' in card and 'Attribution 4.0 International' in lic
    pool=sorted((s for s in m.siblings if s.rfilename.startswith('data/train-') and s.rfilename.endswith('.parquet') and s.lfs and isinstance(s.size,int) and 0<s.size<=CAP),key=lambda x:x.rfilename)
    assert len(pool)>=n
    X=[];Y=[];G=[];L=[];S=[];seen=set();ids=set();pending=[];total=0;seconds=0
    def flush():
        if pending:
            X.extend(extract(pending));pending.clear()
    for ix in np.linspace(0,len(pool)-1,n,dtype=int):
        s=pool[ix];p=checked(DATA,m.sha,s,work);total+=s.size;before=len(Y)
        for b in pq.ParquetFile(p).iter_batches(batch_size=16,columns=['audio','id','language','endpoint_bool','dataset','synthetic','midfiller','endfiller']):
            for r in b.to_pylist():
                if r['language'] not in ('eng','tur') or r['endpoint_bool'] is None or not r['dataset'] or not r['id']:continue
                raw=r['audio']['bytes']
                if not raw:continue
                h=hashlib.sha256(raw).hexdigest()
                if h in seen or r['id'] in ids:continue
                try:x,sr=sf.read(io.BytesIO(raw),dtype='float32')
                except (RuntimeError,ValueError):continue
                if x.ndim==2:x=x.mean(1)
                if sr<=0 or len(x)<sr//4 or not np.isfinite(x).all():continue
                seconds+=len(x)/sr
                if sr!=16000:
                    g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
                x=x[-128000:];x=np.pad(x,(128000-len(x),0)).astype('float32')
                pending.append(x);Y.append([int(r['endpoint_bool'])]+[int(r[k]) if r[k] is not None else -1 for k in ('midfiller','endfiller')])
                G.append(str(r['dataset']));L.append(r['language']);S.append(bool(r['synthetic']));seen.add(h);ids.add(r['id'])
                if len(pending)>=8:flush()
                if len(Y)-before>=per:break
            if len(Y)-before>=per:break
        flush()
        blob=p.resolve();p.unlink(missing_ok=True)
        if blob!=p:blob.unlink(missing_ok=True)
        emit(event='encoder_shard',records=len(Y),bytes_read=total)
    assert len(Y)>=1800 and len(X)==len(Y) and len(set(G))>=6
    emit(event='encoder_coverage',revision=m.sha,records=len(Y),hours=seconds/3600,bytes_read=total,languages=dict(collections.Counter(L)),groups=len(set(G)),aux_labels=int((np.asarray(Y)[:,1:]>=0).sum()))
    return tuple(np.asarray(x) for x in (X,Y,G,L,S))
def train(work,track,n,per):
    import torch
    from torch import nn
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import confusion_matrix,balanced_accuracy_score
    torch.set_num_threads(2);torch.manual_seed(762);rng=np.random.default_rng(762)
    api=HfApi(token=False);X,Y,G,L,S=gather(api,work,encoder(api,track,work),n,per)
    for tr,rest in GroupShuffleSplit(n_splits=60,test_size=.4,random_state=762).split(X,Y[:,0],G):
        if len(tr)<600 or len(set(Y[tr,0]))!=2 or len(set(G[rest]))<4:continue
        for a,b in GroupShuffleSplit(n_splits=30,test_size=.5,random_state=763).split(X[rest],Y[rest,0],G[rest]):
            ca,de=rest[a],rest[b]
            if min(len(ca),len(de))>=150 and len(set(Y[ca,0]))==len(set(Y[de,0]))==2:break
        else:continue
        break
    else:raise ValueError('no source-disjoint cohort')
    assert not any(set(G[a])&set(G[b]) for a,b in ((tr,ca),(tr,de),(ca,de)))
    mu=X[tr].mean((0,1));sd=X[tr].std((0,1)).clip(.001);X=(X-mu)/sd
    class Head(nn.Module):
        def __init__(self,temporal):
            super().__init__();self.temporal=temporal;self.rnn=nn.GRU(X.shape[2],64,batch_first=True) if temporal else None
            self.out=nn.Sequential(nn.Linear(64 if temporal else X.shape[2]*2,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,3))
        def forward(self,x):
            z=self.rnn(x)[0][:,-1] if self.temporal else torch.cat((x.mean(1),x[:,-1]),dim=1)
            return self.out(z)
    def score(y,p,t):
        tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
        return dict(n=len(y),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),false_complete=fp/max(1,fp+tn),balanced_accuracy=((tp/max(1,tp+fn))+(tn/max(1,tn+fp)))/2,confusion=[[tn,fp],[fn,tp]])
    for temporal in (False,True):
        net=Head(temporal);opt=torch.optim.AdamW(net.parameters(),lr=.001)
        def probs(ix):
            net.eval()
            with torch.no_grad():return np.concatenate([torch.sigmoid(net(torch.from_numpy(X[j]))).numpy() for j in np.array_split(ix,max(1,math.ceil(len(ix)/128)))])
        for ep in range(8):
            net.train()
            for b in np.array_split(rng.permutation(tr),math.ceil(len(tr)/64)):
                z=net(torch.from_numpy(X[b]));y=torch.from_numpy(Y[b].astype('float32'));mask=y>=0
                loss=(torch.nn.functional.binary_cross_entropy_with_logits(z,y.clamp(0,1),reduction='none')*mask).sum()/mask.sum()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            emit(event='encoder_head_epoch',track=track,temporal=temporal,epoch=ep+1,cal_balanced_accuracy=float(balanced_accuracy_score(Y[ca,0],probs(ca)[:,0]>=.5)))
        cp,dp=probs(ca),probs(de)
        grid=[(float(t),score(Y[ca,0],cp[:,0],t)) for t in np.r_[np.arange(.5,1,.025),.995]]
        ok=[(t,r) for t,r in grid if r['precision']>=.95 and r['false_complete']<=.05 and r['recall']>=.5]
        t,cr=max(ok,key=lambda v:v[1]['recall']) if ok else (1.01,score(Y[ca,0],cp[:,0],1.01))
        dr=score(Y[de,0],dp[:,0],t)
        strata={}
        for l in ('eng','tur'):
            ix=L[de]==l
            if ix.any() and len(set(Y[de[ix],0]))==2:strata[l]=score(Y[de[ix],0],dp[ix,0],t)
        aux={}
        for i,k in ((1,'midfiller'),(2,'endfiller')):
            ix=Y[de,i]>=0
            if ix.any() and len(set(Y[de[ix],i]))==2:aux[k]=score(Y[de[ix],i],dp[ix,i],.5)
        emit(experiment='v7_'+track+('_gru' if temporal else '_pooled'),train=len(tr),cal_records=len(ca),dev_records=len(de),threshold=t,cal_gate=bool(ok),cal=cr,dev=dr,dev_at_half=score(Y[de,0],dp[:,0],.5),language=strata,auxiliary=aux,quality_gate_pass=bool(ok and dr['precision']>=.95 and dr['false_complete']<=.05 and dr['recall']>=.5),scope='frozen encoder, observed window, training-pool source holdout, no speaker IDs, no official test; no causal or four-state claim',release_eligible=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('track',choices=['whisper','wavlm']);a.add_argument('--shards',type=int,default=8);a.add_argument('--per-shard',type=int,default=500);v=a.parse_args()
    assert 4<=v.shards<=12 and 300<=v.per_shard<=800
    with tempfile.TemporaryDirectory() as w:train(w,v.track,v.shards,v.per_shard)
