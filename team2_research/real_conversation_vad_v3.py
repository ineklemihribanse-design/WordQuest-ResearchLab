"""Research on real two-channel public DataHive audio, weak transcript-region labels.
No identities, audio or transcript contents in output. No diagnostic or device claims.
"""
import argparse,pathlib,collections,json,hashlib,time,math
import numpy as np
from voice_real_pilot import out,license_is,download,digest,counts
from streaming_zipformer_queue import verify_file
def run(work):
    import soundfile as sf,onnxruntime as ort,webrtcvad,torch
    from scipy.signal import resample_poly
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from huggingface_hub import HfApi
    torch.set_num_threads(1);torch.manual_seed(762)
    api=HfApi(token=False);repo='datahiveai/en-us-conversations-sample';m=api.dataset_info(repo,files_metadata=True)
    assert license_is(m.card_data.license,'cc-by-4.0') and not m.gated
    meta=verify_file(api,repo,m,'preview/metadata.jsonl',work,'dataset')
    rows=[];parent={}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:x=parent[x]
        return x
    for line in meta.read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line);ids=[str(s['speaker_id']) for s in r['speakers']];assert len(ids)==2
        parent[root(ids[0])]=root(ids[1]);rows.append((r,ids))
    groups=collections.defaultdict(list)
    for r,ids in rows:groups[root(ids[0])].append((r,ids))
    assert len(groups)>=3
    sets={s:[] for s in ('fit','cal','dev')}
    for g in sorted(groups.values(),key=lambda g:(-len(g),hashlib.sha256(g[0][1][0].encode()).hexdigest())):
        s=min(sets,key=lambda s:len(sets[s])/({'fit':.6,'cal':.2,'dev':.2}[s]));sets[s].extend(g)
    speakers={s:{sid for _,ids in v for sid in ids} for s,v in sets.items()}
    assert not any(speakers[a]&speakers[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    sil=work/'silero.onnx';download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',sil)
    assert digest(sil)=='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(sil),sess_options=opt,providers=['CPUExecutionProvider'])
    names={s.rfilename for s in m.siblings};data={s:[] for s in sets};seen=set();start=time.monotonic();coverage=collections.Counter()
    for split,items in sets.items():
        for row,ids in items:
            value=row.get('file_name') or row.get('filename') or row.get('audio')
            if isinstance(value,dict):value=value.get('path')
            if not isinstance(value,str):continue
            name='preview/'+pathlib.PurePosixPath(value).name
            if name not in names or not name.endswith('.ogg'):continue
            p=verify_file(api,repo,m,name,work,'dataset');ah=digest(p)
            if ah in seen:raise ValueError('duplicate audio')
            seen.add(ah);audio,sr=sf.read(p,dtype='float32',always_2d=True);assert audio.shape[1]==2
            tr=[(float(v['start']),float(v['end']),int(v['channel'])) for v in row['transcript'] if int(v['channel']) in (0,1)]
            # Six equally spaced 12s regions per session, no boundary-aware selection.
            for start_s in np.linspace(0,max(0,len(audio)/sr-12),6):
                a=int(start_s*sr);z=audio[a:a+12*sr];g=math.gcd(sr,16000);z=resample_poly(z,16000//g,sr//g,axis=0).astype('float32')
                n=len(z)//512*512
                if n<16000:continue
                z=z[:n];tt=a/sr+(np.arange(n//512)+.5)*.032
                for ch in (0,1):
                    x=z[:,ch];other=z[:,1-ch];state=np.zeros((2,1,128),dtype='float32');ctx=np.zeros(64,dtype='float32');w=webrtcvad.Vad(2);f=[];prev=0.;cursor=0;wp=[]
                    for i in range(0,n,512):
                        fr=x[i:i+512];pr,state=session.run(None,{'input':np.concatenate((ctx,fr))[None,:],'state':state,'sr':np.array(16000,dtype='int64')});pr=float(pr.item());ctx=fr[-64:]
                        while cursor+320<=i+512:
                            wp.append(float(w.is_speech(np.clip(x[cursor:cursor+320]*32768,-32768,32767).astype('<i2').tobytes(),16000)));cursor+=320
                        f.append([pr,prev,float(np.mean(wp[-4:])) if wp else 0.,np.log10(np.sqrt(np.mean(fr*fr))+1e-6),np.log10(np.sqrt(np.mean(other[i:i+512]**2))+1e-6)]);prev=pr
                    label=np.zeros(len(tt),dtype='u1');mask=np.ones(len(tt),dtype=bool);over=np.zeros(len(tt),dtype=bool)
                    for u,v,c in tr:
                        if c==ch:
                            label[(tt>=u)&(tt<=v)]=1
                            mask[(abs(tt-u)<.25)|(abs(tt-v)<.25)]=False
                        else:over|=(tt>=u)&(tt<=v)
                    data[split].append((np.asarray(f,dtype='float32'),label,mask,over))
            coverage[split]+=1;p.unlink(missing_ok=True)
        out(dict(event='real_vad_checkpoint',calls=dict(coverage),elapsed_s=time.monotonic()-start))
    assert all(coverage[s]>=3 for s in sets),'insufficient independent audio sessions'
    def flat(s):
        return np.concatenate([x[m] for x,y,m,o in data[s]]),np.concatenate([y[m] for x,y,m,o in data[s]])
    x,y=flat('fit');c,d=flat('cal');e,f=flat('dev');assert len(set(y))==2 and len(set(d))==2 and len(set(f))==2
    def report(name,cp,dp,secs,parameters=None):
        opts=[(float(t),counts(d,cp>=t)) for t in np.arange(.1,.991,.02)]
        ok=[(t,r) for t,r in opts if r['far']<=.02 and r['tp']>=20]
        t,r=max(ok or opts,key=lambda z:(z[1]['f1'] or 0))
        out(dict(experiment='real_conversation_vad_'+name,threshold=t,cal_gate=bool(ok),cal=r,dev=counts(f,dp>=t),training_s=secs,parameters=parameters,calls=dict(coverage),speakers={s:len(v) for s,v in speakers.items()},scope='real channel recordings; weak transcript intervals; untranscribed speech possible; not true speech-boundary gold'))
    report('silero',c[:,0],e[:,0],0)
    for name,model in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=762))]:
        t=time.monotonic();model.fit(x,y);secs=time.monotonic()-t;report(name,model.predict_proba(c)[:,1],model.predict_proba(e)[:,1],secs)
    from torch import nn
    from torch.nn import functional as F
    class GRU(nn.Module):
        def __init__(self,n):
            super().__init__();self.r=nn.GRU(5,n,batch_first=True);self.l=nn.Linear(n,1)
        def forward(self,x):return self.l(self.r(x)[0]).squeeze(-1)
    def pack(rows):
        length=max(len(r[0]) for r in rows);x=np.zeros((len(rows),length,5),dtype='float32');y=np.zeros((len(rows),length),dtype='float32');w=np.zeros((len(rows),length),dtype=bool)
        for i,(a,b,c,d) in enumerate(rows):x[i,:len(a)]=a;y[i,:len(a)]=b;w[i,:len(a)]=c
        return tuple(torch.from_numpy(z) for z in (x,y,w))
    for size in (16,32):
        torch.manual_seed(762);model=GRU(size);optim=torch.optim.Adam(model.parameters(),lr=.004);t=time.monotonic()
        for epoch in range(4):
            model.train()
            for idx in torch.randperm(len(data['fit'])).split(16):
                x,y,w=pack([data['fit'][int(i)] for i in idx]);loss=F.binary_cross_entropy_with_logits(model(x)[w],y[w]);optim.zero_grad();loss.backward();optim.step()
        secs=time.monotonic()-t;model.eval()
        def pred(s):
            a=[]
            with torch.inference_mode():
                for j in range(0,len(data[s]),16):
                    x,y,w=pack(data[s][j:j+16]);a.append(model(x).sigmoid()[w].numpy())
            return np.concatenate(a)
        report('gru'+str(size),pred('cal'),pred('dev'),secs,sum(p.numel() for p in model.parameters()))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
