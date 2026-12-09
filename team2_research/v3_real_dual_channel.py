"""Real dual-channel DataHive development: VAD + future floor projection.
Source timings are automatic, not human gold or semantic end-of-turn labels.
Group connected speakers and sessions before selecting samples. Never log content.
"""
import argparse,collections,contextlib,hashlib,json,logging,os,pathlib,time
import numpy as np
from v3_datahive_sync import fetch
def run(work,report):
    import soundfile as sf,webrtcvad
    from scipy.signal import resample_poly
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from voice_real_pilot import counts
    m,files=fetch(work)
    rows=[json.loads(l) for l in files['preview/metadata.jsonl'].read_text().splitlines() if l.strip()]
    assert len(rows)==36
    # Connected components ensure a recurring speaker cannot cross a split.
    parent={}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(a,b):parent[root(a)]=root(b)
    records=[]
    for row in rows:
        speakers=row['speakers'];assert len(speakers)==2
        byrole={s['role']:s for s in speakers};assert set(byrole)=={'caller','callee'}
        left,right=byrole['caller'],byrole['callee'];ids=[str(s['speaker_id']) for s in (left,right)]
        assert all(s.get('speaker_id') is not None and s.get('age_band') in ('18-30','31-45','46+') for s in (left,right)) or all(s.get('speaker_id') is not None for s in (left,right))
        # Unknown age records excluded, not treated as adult.
        if any(s.get('age_band') not in ('18-30','31-45','46+') for s in (left,right)):continue
        join(*ids)
        name=row.get('file_name',row.get('filename',row.get('audio')))
        if not isinstance(name,str):raise ValueError('missing audio file key')
        name='preview/'+pathlib.PurePosixPath(name).name
        assert name in files
        records.append((row,name,ids,left['channel'],right['channel']))
    groups=collections.defaultdict(list)
    for item in records:groups[root(item[2][0])].append(item)
    assert len(groups)>=6,'not enough independent speaker components'
    splits={s:[] for s in ('fit','cal','dev')}
    # Greedy balancing by duration, deterministic and without outcome labels.
    for g in sorted(groups.values(),key=lambda g:(-sum(float(r[0]['duration_seconds']) for r in g),hashlib.sha256(g[0][2][0].encode()).hexdigest())):
        target=min(splits,key=lambda s:sum(float(r[0]['duration_seconds']) for r in splits[s])/{'fit':.6,'cal':.2,'dev':.2}[s])
        splits[target].extend(g)
    speakers={s:{i for r in rows for i in r[2]} for s,rows in splits.items()}
    assert all(len(v)>=2 for v in speakers.values()) and not any(speakers[a]&speakers[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    bank={s:{'vad':[],'turn':[]} for s in splits};coverage={};seen=set()
    for split,items in splits.items():
        seconds=0
        for row,name,ids,left,right in items:
            raw=files[name]
            h=hashlib.sha256(raw.read_bytes()).digest();assert h not in seen;seen.add(h)
            x,sr=sf.read(raw,dtype='float32',always_2d=True);assert x.shape[1]==2 and np.isfinite(x).all()
            if sr!=16000:
                import math
                g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g,axis=0).astype('float32')
            n=len(x)//1600;x=x[:n*1600];assert n>100;seconds+=n*.1
            truth=np.zeros((n,2),dtype=bool);valid=np.ones((n,2),dtype=bool)
            for seg in row['transcript']:
                ch=0 if seg['channel']==left else 1 if seg['channel']==right else None
                assert ch is not None
                a=max(0,min(n,int(float(seg['start'])*10)));b=max(a,min(n,int(np.ceil(float(seg['end'])*10))))
                truth[a:b,ch]=True
                for t in (a,b):valid[max(0,t-2):min(n,t+2),ch]=False
            # Causal 100 ms frame features. No transcript or labels as input.
            blocks=x.reshape(n,1600,2);rms=np.log10(np.sqrt(np.mean(blocks*blocks,axis=1))+1e-6)
            w=np.zeros((n,2),dtype='float32')
            for ch in (0,1):
                vad=webrtcvad.Vad(2)
                for i,frame in enumerate(blocks[:,:,ch]):
                    w[i,ch]=np.mean([vad.is_speech(np.clip(frame[j:j+320]*32768,-32768,32767).astype('<i2').tobytes(),16000) for j in range(0,1600,320)])
            f=np.column_stack([rms,w])
            for ch in (0,1):
                other=1-ch
                for i in range(10,n-11):
                    hist=f[i-10:i+1]
                    z=np.r_[f[i,[ch,other,2+ch,2+other]],hist[:,[ch,other,2+ch,2+other]].mean(0),hist[-3:,[ch,other,2+ch,2+other]].mean(0)]
                    if valid[i,ch] and i%2==0:bank[split]['vad'].append((z,int(truth[i,ch]),float(w[i,ch])))
                    # Candidate pause after recent speech; predict resumption within 1s.
                    # Label uses future transcript coverage only, never fed into features.
                    if w[i,ch]<=.2 and w[i-5:i,ch].max()>=.6 and i%2==0:
                        future=truth[i+1:i+11,ch];other_future=truth[i+1:i+11,other]
                        if future.sum()>=2:label=0
                        elif other_future.sum()>=2:label=1
                        else:continue
                        bank[split]['turn'].append((z,label,float(w[i,ch])))
        coverage[split]=dict(sessions=len(items),speakers=len(speakers[split]),hours=seconds/3600,**{k:len(v) for k,v in bank[split].items()})
    report.append(dict(event='dual_channel_coverage',revision=m.sha,coverage=coverage,scope='automatic segment timing; no human endpoint labels'))
    for task in ('vad','turn'):
        def xy(s):
            rows=bank[s][task];assert len(rows)>=100 and len({r[1] for r in rows})==2
            return np.stack([r[0] for r in rows]),np.array([r[1] for r in rows])
        x,y=xy('fit');c,d=xy('cal');e,f=xy('dev')
        if task=='vad':
            report.append(dict(experiment='real_dual_channel_webrtc',dev=counts(f,np.array([r[2] for r in bank['dev'][task]])>=.5)))
        for name,model in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,class_weight='balanced',random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=762))]:
            t0=time.monotonic();model.fit(x,y);elapsed=time.monotonic()-t0;cp=model.predict_proba(c)[:,1];dp=model.predict_proba(e)[:,1]
            opts=[(float(t),counts(d,cp>=t)) for t in np.linspace(.1,.99,40)]
            good=[(t,r) for t,r in opts if r['far']<=.02 and r['tp']>=20]
            t,r=max(good or opts,key=lambda z:(z[1]['f1'] or 0) if good else -(z[1]['far'] or 0))
            report.append(dict(experiment='real_dual_channel_'+task+'_'+name,fit_frames=len(x),train_s=elapsed,threshold=t,cal_gate=bool(good),cal=r,dev=counts(f,dp>=t),scope='automatic segment labels; turn predicts resumption vs other-channel activity, NOT semantic completion'))
    report.append(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);report=[];logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):run(a.work,report)
    except Exception as e:
        report.append(dict(status='FAILED_REDACTED',error_type=type(e).__name__));print('\n'.join(json.dumps(r,allow_nan=False) for r in report),flush=True);raise SystemExit(1)
    print('\n'.join(json.dumps(r,allow_nan=False) for r in report),flush=True)
