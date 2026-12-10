"""FireRed streaming DFSMN vs Silero on speaker-disjoint real conversations.
Verified public model, restricted weights-only deserialization. Weak transcript
interval labels; 25ms/10ms features, chunked causal inference, not live hardware.
"""
import argparse,pathlib,collections,json,hashlib,math,time
import numpy as np
from voice_real_pilot import out,license_is,download,digest,counts
from streaming_zipformer_queue import verify_file
from reliability_v5 import select_threshold,audit
def run(work):
    import torch,soundfile as sf,onnxruntime as ort
    from scipy.signal import resample_poly
    from huggingface_hub import HfApi
    from fireredvad.core.audio_feat import AudioFeat
    from fireredvad.core.detect_model import DetectModel
    torch.set_num_threads(1);api=HfApi(token=False)
    repo='FireRedTeam/FireRedVAD';m=api.model_info(repo,revision='b84d013776b598d52519b13d834061800d285f25',files_metadata=True)
    assert license_is(m.card_data.license,'apache-2.0')
    f={n:verify_file(api,repo,m,'Stream-VAD/'+n,work,'model') for n in ('cmvn.ark','model.pth.tar')}
    # Never fall back to unsafe pickle loading even if checkpoint schema changes.
    with torch.serialization.safe_globals([argparse.Namespace]):
        package=torch.load(f['model.pth.tar'],map_location='cpu',weights_only=True)
    args=package['args'];assert args.N2==0,'lookahead model cannot be called causal'
    model=DetectModel(args);model.load_state_dict(package['model_state_dict'],strict=True);model.eval()
    feat=AudioFeat(str(f['cmvn.ark']))
    sil=work/'silero.onnx';download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',sil)
    assert digest(sil)=='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    sr=ort.InferenceSession(str(sil),sess_options=opt,providers=['CPUExecutionProvider'])
    src='datahiveai/en-us-conversations-sample';d=api.dataset_info(src,files_metadata=True)
    assert license_is(d.card_data.license,'cc-by-4.0') and not d.gated
    meta=verify_file(api,src,d,'preview/metadata.jsonl',work,'dataset')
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
    for r,ids in rows:groups[root(ids[0])].append(r)
    sets={'fit':[],'cal':[],'dev':[]}
    for g,v in sorted(groups.items(),key=lambda kv:(-len(kv[1]),hashlib.sha256(kv[0].encode()).hexdigest())):
        s=min(sets,key=lambda k:sum(len(x[1]) for x in sets[k])/({'fit':.6,'cal':.2,'dev':.2}[k]));sets[s].append((g,v))
    assert all(sets.values())
    names={s.rfilename for s in d.siblings};data={s:[] for s in sets};seen=set();coverage=collections.Counter()
    parity_checked=False;timing=collections.Counter()
    for split,components in sets.items():
        for group,items in components:
            for row in items:
                v=row.get('file_name') or row.get('filename') or row.get('audio')
                if isinstance(v,dict):v=v.get('path')
                if not isinstance(v,str):continue
                name='preview/'+pathlib.PurePosixPath(v).name
                if name not in names or not name.endswith('.ogg'):continue
                p=verify_file(api,src,d,name,work,'dataset');h=digest(p);assert h not in seen;seen.add(h)
                a,rate=sf.read(p,dtype='float32',always_2d=True);assert a.shape[1]==2
                tr=[(float(v['start']),float(v['end']),int(v['channel'])) for v in row['transcript'] if int(v['channel']) in (0,1)]
                for start_s in np.linspace(0,max(0,len(a)/rate-8),3):
                    start=int(start_s*rate);z=a[start:start+8*rate];g=math.gcd(rate,16000);z=resample_poly(z,16000//g,rate//g,axis=0).astype('float32')
                    n=len(z)//512*512
                    if n<16000:continue
                    for ch in (0,1):
                        x=z[:n,ch];pcm=np.clip(x*32768,-32768,32767).astype('int16')
                        t=time.perf_counter();f,_=feat.extract(pcm);cache=None;pr=[]
                        with torch.inference_mode():
                            for block in f.split(16,dim=0):
                                y,cache=model.forward(block.unsqueeze(0),caches=cache);pr.extend(y.reshape(-1).tolist())
                            if not parity_checked:
                                full,_=model.forward(f.unsqueeze(0));assert np.max(np.abs(full.reshape(-1).numpy()-np.asarray(pr)))<1e-4,'streaming parity mismatch';parity_checked=True
                        timing['firered']+=time.perf_counter()-t
                        assert len(pr)==len(f) and np.isfinite(pr).all()
                        state=np.zeros((2,1,128),dtype='float32');ctx=np.zeros(64,dtype='float32');sp=[]
                        t=time.perf_counter()
                        for i in range(0,n,512):
                            frame=x[i:i+512];v,state=sr.run(None,{'input':np.concatenate((ctx,frame))[None,:],'state':state,'sr':np.array(16000,dtype='int64')});sp.append(float(v.item()));ctx=frame[-64:]
                        timing['silero']+=time.perf_counter()-t
                        # Compare evidence on common 32ms decision times. Use only
                        # FireRed frames whose 25ms window has fully arrived.
                        decision=(np.arange(n//512)+1)*.032
                        idx=np.floor((decision-.025)/.010+1e-7).astype(int)
                        valid=(idx>=0)&(idx<len(pr));tt=start/rate+decision-.016
                        label=np.zeros(len(tt),dtype='u1');mask=valid.copy()
                        for u,v,c in tr:
                            if c==ch:label[(tt>=u)&(tt<=v)]=1;mask[(abs(tt-u)<.25)|(abs(tt-v)<.25)]=False
                        # Causal temporal features, available only through the current frame.
                        ps=np.asarray(sp);pf=np.zeros_like(ps);pf[valid]=np.asarray(pr)[idx[valid]]
                        energy=np.log10(np.sqrt(np.mean(x.reshape(-1,512)**2,axis=1))+1e-6)
                        opposite=z[:n,1-ch];other=np.log10(np.sqrt(np.mean(opposite.reshape(-1,512)**2,axis=1))+1e-6)
                        base=np.c_[ps,pf,energy,other,energy-other]
                        features=[base]
                        for lag in (1,2,4,8,16):
                            features.append(base[np.maximum(0,np.arange(len(base))-lag)])
                        feat_rows=np.concatenate(features,axis=1).astype('float32')
                        data[split].append((label[mask],ps[mask],pf[mask],group,feat_rows[mask]))
                        timing['audio_seconds']+=n/16000
                coverage[split]+=1;p.unlink(missing_ok=True)
        out(dict(event='firered_v5_coverage',split=split,calls=coverage[split],groups=len(components)))
    assert all(coverage[s]>=5 for s in sets) and parity_checked
    def pack(s):
        rows=data[s];return np.concatenate([r[0] for r in rows]),np.concatenate([r[1] for r in rows]),np.concatenate([r[2] for r in rows]),np.concatenate([np.full(len(r[0]),r[3]) for r in rows])
    fy,fs,ff,fg=pack('fit');cy,cs,cf,cg=pack('cal');dy,ds,df,dg=pack('dev')
    assert not set(cg)&set(dg) and not set(fg)&set(cg) and not set(fg)&set(dg)
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fx,cx,dx=[np.concatenate([r[4] for r in data[s]]) for s in ('fit','cal','dev')]
    learned=[]
    assert len(set(fy))==2
    for name,m in [('causal_logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,random_state=762))),('causal_gradient',HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=2,random_state=762))]:
        m.fit(fx,fy);learned.append((name,m.predict_proba(cx)[:,1],m.predict_proba(dx)[:,1]))
    out(dict(event='vad_v6_fit',frames=len(fy),speakers_components=len(set(fg)),features=fx.shape[1],scope='weak transcript-region supervision, real dual channel recordings'))
    for name,cp,dp in [('silero',cs,ds),('firered',cf,df),('mean_fusion',(cs+cf)/2,(ds+df)/2),('consensus_min',np.minimum(cs,cf),np.minimum(ds,df))]+learned:
        grid=np.r_[np.arange(.1,.991,.02),.995,1.01];opts=[(float(t),counts(cy,cp>=t)) for t in grid]
        ok=[(t,r) for t,r in opts if r['far']<=.02 and r['tp']>=20]
        t,r=max(ok,key=lambda z:z[1]['f1'] or 0) if ok else (1.01,counts(cy,cp>=1.01))
        out(dict(experiment='vad_v6_causal_fusion',model=name,threshold=t,cal_gate=bool(ok),cal=r,dev=counts(dy,dp>=t),dev_groups=len(set(dg)),timing_rtf={k:timing[k]/timing['audio_seconds'] for k in ('firered','silero')},quality_gate_pass=bool(ok and counts(dy,dp>=t)['far']<=.02 and (counts(dy,dp>=t)['f1'] or 0)>=.95),scope='weak transcript intervals; reused public development data; causal frame scores, offline feature batching; no hardware or human boundary gold',release_eligible=False))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
