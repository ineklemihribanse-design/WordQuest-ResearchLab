"""DuplexLab actual clean speech, simulated changing echo paths, trained protection gate.
No room/device evidence, no phone diagnostics. Each split uses disjoint speakers.
"""
import argparse,collections,pathlib,time,math
import numpy as np
from voice_real_pilot import out,counts
from stream_scale import stream,decode,partition
def run(work):
    from scipy.signal import lfilter
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from pywebrtc_audio import AudioProcessor
    caps={'fit':96,'cal':48,'dev':48};groups={s:collections.defaultdict(list) for s in caps};seen=set()
    for name,pq in stream(work,5):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for row in batch.to_pylist():
                sid=str(row['speaker_id']);split=partition(sid)
                if sum(map(len,groups[split].values()))>=caps[split] or len(groups[split].get(sid,[]))>=12:continue
                d=decode(row)
                if d is None:continue
                x,h=d
                if h in seen or len(x)<48000:continue
                seen.add(h);groups[split][sid].append(x[:80000])
        if all(sum(map(len,groups[s].values()))>=caps[s] for s in caps):break
    assert all(len(v)>=4 for v in groups.values())
    def energy(x):return np.mean(x*x)+1e-10
    def db(x,y):return 10*np.log10(energy(x)/energy(y))
    def corr(a,b):return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8))
    def process(mic,far,delay,ns):
        ap=AudioProcessor(sample_rate=16000,echo_cancellation=True,noise_suppression=ns,auto_gain_control=False,stream_delay_ms=delay)
        return np.concatenate([np.asarray(ap.process(mic[i:i+160].copy(),far[i:i+160].copy()),dtype='float32') for i in range(0,len(mic),160)])
    def construct(split,rows):
        pool=[(s,x) for s,v in sorted(rows.items()) for x in v];rng=np.random.default_rng(762+['fit','cal','dev'].index(split));result=[]
        for i,(sid,near) in enumerate(pool):
            far=next(pool[j%len(pool)][1] for j in range(i+1,i+len(pool)) if pool[j%len(pool)][0]!=sid)
            n=min(len(near),len(far))//160*160
            if n<48000:continue
            far=far[:n].astype('float32')*.5;near=near[:n].astype('float32')*.5
            for delay in (40,80):
                for ser in (-5,5):
                    h=np.zeros(delay*16+641);h[delay*16]=.6;h[delay*16+160]=.18;h[-1]=.10
                    echo=lfilter(h,[1],far).astype('float32')
                    # A changed room path halfway through.
                    h2=np.roll(h,160)*.7
                    e2=lfilter(h2,[1],far).astype('float32')
                    half=(n//320)*160;echo[half:]=e2[half:]
                    truth=np.zeros(n,dtype='float32');truth[16000:]=near[16000:]*np.sqrt(energy(echo)/energy(near))*10**(ser/20)
                    if i%2==0:truth[half:]=0
                    noise=rng.normal(size=n).astype('float32')*.001
                    # Avoid clipping mixtures to preserve known clean target.
                    scale=max(1.,float(np.max(np.abs(truth+echo+noise)))/.9)
                    mic=(truth+echo+noise)/scale;truth/=scale;far2=far/scale
                    enh=process(mic,far2,delay,False);assert enh.shape==mic.shape and np.isfinite(enh).all()
                    features=[];labels=[];active=[]
                    # 80ms blocks, lagged far-end features only; no true delay or near label as input.
                    for j in range(0,n-1280+1,1280):
                        m=mic[j:j+1280];e=enh[j:j+1280];t=truth[j:j+1280]
                        refs=[far2[j-d:j-d+1280] for d in (0,320,640,1280,1920) if j>=d]
                        cs=[abs(corr(m,r)) for r in refs]
                        features.append([np.log10(energy(m)),np.log10(energy(e)),np.log10(energy(e)/energy(m)),max(cs,default=0.),np.log10(energy(far2[j:j+1280])),abs(corr(m,e))])
                        labels.append(int(energy(e-t)>energy(m-t)*1.05))
                        active.append(bool(energy(t)>1e-7))
                    result.append((np.asarray(features),np.asarray(labels),np.asarray(active),mic,enh,truth))
        return result
    data={s:construct(s,v) for s,v in groups.items()}
    out(dict(event='duplex_echo_coverage',scenarios={s:len(v) for s,v in data.items()},speakers={s:len(v) for s,v in groups.items()},scope='real clean speech, simulated echo and noise'))
    def xy(rows):return np.concatenate([r[0] for r in rows]),np.concatenate([r[1] for r in rows])
    x,y=xy(data['fit']);assert len(set(y))==2
    def evaluate(rows,m=None,threshold=.5,mode='gate',smooth=False):
        total=collections.defaultdict(list);bypass=0;frames=0
        for x,y,active,mic,enh,truth in rows:
            p=m.predict_proba(x)[:,1] if m is not None else np.zeros(len(x))
            previous=0.
            for j in range(len(x)):
                a=j*1280;b=a+1280;t=truth[a:b];raw=mic[a:b];clean=enh[a:b]
                use_raw=(mode=='raw' or (mode=='gate' and p[j]>=threshold))
                alpha=float(use_raw)
                if smooth and mode=='gate':
                    alpha=float(np.clip((p[j]-threshold)/.25,0,1))
                    # Crossfade first 10 ms; block must already have arrived (80ms lookahead).
                    ramp=np.r_[np.linspace(previous,alpha,160),np.full(1120,alpha)].astype('float32')
                    z=ramp*raw+(1-ramp)*clean;previous=alpha
                else:z=raw if use_raw else clean
                key='double_talk' if active[j] else 'echo_only'
                total[key].append(float(db(raw-t,z-t)));bypass+=alpha;frames+=1
        return dict(mean_raw_mix=bypass/frames,frames=frames,groups={k:dict(blocks=len(v),median_error_reduction_db=float(np.median(v)),p10_db=float(np.percentile(v,10)),negative_fraction=float(np.mean(np.array(v)<-.1))) for k,v in total.items()})
    for mode in ('raw','aec'):
        out(dict(experiment='duplex_echo_baseline',mode=mode,dev=evaluate(data['dev'],mode=mode)))
    for name,m in [('logistic',LogisticRegression(max_iter=300,class_weight='balanced',random_state=762)),('hist_gradient',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=762))]:
        t0=time.monotonic();m.fit(x,y);elapsed=time.monotonic()-t0
        # Pick on calibration: improve double-talk without sacrificing echo-only protection.
        for smooth in (False,True):
            grid=[(t,evaluate(data['cal'],m,t,smooth=smooth)) for t in (.1,.2,.35,.5,.65,.8)]
            feasible=[(t,r) for t,r in grid if r['groups']['double_talk']['negative_fraction']<=.03 and r['groups']['echo_only']['median_error_reduction_db']>=3]
            t,r=min(feasible or grid,key=lambda z:(z[1]['groups']['double_talk']['negative_fraction'],-z[1]['groups']['echo_only']['median_error_reduction_db']))
            out(dict(experiment='duplex_echo_v3_protection',model=name,smoothed_mix=smooth,fit_blocks=len(x),train_seconds=elapsed,threshold=t,cal_gate=bool(feasible),cal=r,dev=evaluate(data['dev'],m,t,smooth=smooth),scope='offline 80ms buffered block; simulated changing echo; crossfade not device-validated'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
