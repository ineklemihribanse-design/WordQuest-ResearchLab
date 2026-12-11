"""V6 causal GRU double-talk with matched WebRTC features on real clean speech mixed with simulated echo.
Independent speaker partitions, threshold selection on calibration, no physical-room claim.
"""
import collections,json,pathlib,tempfile,time
import webrtcvad
import numpy as np
from scipy.signal import lfilter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from stream_scale import stream,decode,partition
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def energy(x):return float(np.mean(x*x))+1e-10
def corr(a,b):return abs(float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8)))
def run(work):
    caps={'fit':72,'cal':36,'dev':36};groups={s:collections.defaultdict(list) for s in caps};seen=set()
    for name,pq in stream(work,5):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for row in batch.to_pylist():
                sid=str(row['speaker_id']);split=partition(sid)
                if sum(map(len,groups[split].values()))>=caps[split] or len(groups[split].get(sid,[]))>=9:continue
                d=decode(row)
                if d is None:continue
                x,h=d
                if h in seen or len(x)<48000:continue
                seen.add(h);groups[split][sid].append(x[:64000])
        if all(sum(map(len,groups[s].values()))>=caps[s] for s in caps):break
    assert all(len(v)>=4 for v in groups.values())
    def construct(split):
        pool=[(s,x) for s,v in sorted(groups[split].items()) for x in v];rng=np.random.default_rng(982+list(caps).index(split));out=[]
        for i,(sid,near) in enumerate(pool):
            far=next(pool[j%len(pool)][1] for j in range(i+1,i+len(pool)) if pool[j%len(pool)][0]!=sid)
            n=min(len(near),len(far))//320*320
            for delay in (30,70,110):
                for ser in (-8,0,8,None):
                    near2=near[:n].copy();far2=far[:n].copy()
                    h=np.zeros(delay*16+481);h[delay*16]=.65;h[delay*16+160]=.20;h[-1]=.12
                    echo=lfilter(h,[1],far2).astype('float32')
                    # Different delay and gain after two seconds.
                    e2=lfilter(np.roll(h,80)*.75,[1],far2).astype('float32');echo[n//2:]=e2[n//2:]
                    truth=np.zeros(n,dtype='float32')
                    onset=16000+(i%5)*320;end=n if i%2 else n//2
                    if ser is not None:truth[onset:end]=near2[onset:end]*np.sqrt(energy(echo)/energy(near2))*10**(ser/20)
                    mic=truth+echo+rng.normal(0,.001,n).astype('float32')
                    scale=max(1.,float(np.max(np.abs(mic)))/.95);mic/=scale;truth/=scale;far2/=scale
                    feats=[];labels=[]
                    detectors=[webrtcvad.Vad(mode) for mode in (1,3) for _ in range(2)]
                    window=np.hanning(320);bands=[(0,6),(6,16),(16,32),(32,64),(64,120),(120,161)]
                    for j in range(0,n,320):
                        a=mic[j:j+320];b=far2[j:j+320];t=truth[j:j+320]
                        # All reference windows are past or current; no oracle path delay.
                        # Causal reference lag search at 5ms resolution, plus least-squares
                        # residual of strongest three delayed references (no oracle delay).
                        refs=[far2[j-d:j-d+320] for d in range(0,2561,80) if j>=d]
                        cs=[corr(a,r) for r in refs]
                        best=np.argsort(cs)[-3:]
                        R=np.stack([refs[k] for k in best],axis=1)
                        gram=R.T@R+np.eye(len(best))*1e-5
                        residual=a-R@np.linalg.solve(gram,R.T@a)
                        base=[np.log10(energy(a)),np.log10(energy(b)),np.log10(energy(a)/energy(b)),max(cs,default=0.),float(np.mean(cs)),float(np.std(cs)),np.log10(energy(residual)/energy(a)),np.log10(energy(residual)),float(np.mean(np.abs(np.diff(residual)))),float(np.mean(np.abs(np.diff(a))))]
                        if feats:
                            prev=feats[-1][:10]
                            base=base+[base[k]-prev[k] for k in (0,2,3,6,7)]
                        else:base=base+[0.]*5
                        # Past 80 ms only: max/min and directional change of residual and echo correlation.
                        hist=[v[:10] for v in feats[-3:]]+[base[:10]]
                        arr=np.asarray(hist)
                        base=base+[float(z) for k in (0,2,3,6,7) for z in (arr[:,k].max(),arr[:,k].min(),arr[-1,k]-arr[0,k])]
                        # WebRTC VAD is an actual streaming speech detector,
                        # NOT an acoustic echo canceller. Evaluate raw and
                        # reference-projected residual separately.
                        def pcm(v):return np.clip(v*32768,-32768,32767).astype('<i2').tobytes()
                        vad=[float(d.is_speech(pcm(v),16000)) for d,v in zip(detectors,(a,residual,a,residual))]
                        # Per-band echo suppression and residual speech cues,
                        # with a causal window (20 ms) and past VAD history.
                        sp=[np.abs(np.fft.rfft(v*window))**2 for v in (a,residual)]
                        spec=[]
                        for lo,hi in bands:
                            ea,er=[float(z[lo:hi].sum())+1e-8 for z in sp]
                            spec.extend((np.log10(er),np.log10(er/ea)))
                        hist=[v[30:34] for v in feats[-3:]]+[vad]
                        feats.append(base+vad+spec+np.asarray(hist).mean(axis=0).tolist())
                        labels.append(energy(t)>max(1e-7,energy(truth)*.04))
                    out.append((np.asarray(feats),np.asarray(labels,dtype=bool),onset//320))
        return out
    data={s:construct(s) for s in caps}
    emit(event='near_end_cohort',speakers={s:len(groups[s]) for s in caps},scenarios={s:len(data[s]) for s in caps})
    x=np.concatenate([v[0] for v in data['fit']]);y=np.concatenate([v[1] for v in data['fit']]);assert len(set(y))==2
    def evaluate(rows,probs,t,hold):
        false_events=missed=events=0;delays=[];timely=0;echo_only=echo_false=0;tp=fp=positive=negative=0
        for (x,y,onset),p in zip(rows,probs):
            run=0;trigger=None
            for j,score in enumerate(p):
                run=run+1 if score>=t else 0
                if run>=hold and trigger is None:trigger=j
            # First sustained truth frame; no trigger before it is accepted.
            idx=np.flatnonzero(y);true=int(idx[0]) if len(idx) else len(y)
            events+=bool(len(idx));false_events+=int(trigger is not None and (trigger<true or not y[max(0,trigger-hold+1):trigger+1].any()))
            if len(idx):
                if trigger is None or trigger<true or not y[max(0,trigger-hold+1):trigger+1].any():missed+=1
                else:
                    dt=(trigger-true+1)*20;delays.append(dt);timely+=int(dt<=150)
            else:
                echo_only+=1;echo_false+=int(trigger is not None)
            z=p>=t;tp+=int((z&y).sum());fp+=int((z&~y).sum());positive+=int(y.sum());negative+=int((~y).sum())
        return dict(scenarios=len(rows),false_interrupt_rate=false_events/len(rows),event_recall=(events-missed)/max(1,events),timely_150ms_recall=timely/max(1,events),echo_only_cases=echo_only,echo_only_false_rate=echo_false/max(1,echo_only),p95_detect_ms=float(np.percentile(delays,95)) if delays else None,frame_recall=tp/max(1,positive),frame_far=fp/max(1,negative))
    # Same simulated scenarios and speaker split; compare frame classifier
    # against a causal recurrent model, never bidirectional or future context.
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pad_sequence
    torch.manual_seed(762);torch.set_num_threads(2)
    mean=x.mean(axis=0);std=np.maximum(x.std(axis=0),1e-5)
    def tensors(row):
        v,y,_=row
        w=np.ones(len(y),dtype=np.float32);idx=np.flatnonzero(y)
        if len(idx):w[idx[idx<idx[0]+7]]=10.
        return torch.tensor((v-mean)/std,dtype=torch.float32),torch.tensor(y,dtype=torch.float32),torch.tensor(w)
    class Causal(nn.Module):
        def __init__(self):
            super().__init__();self.gru=nn.GRU(50,32,batch_first=True);self.head=nn.Linear(32,1)
        def forward(self,z):return self.head(self.gru(z)[0]).squeeze(-1)
    rows=[tensors(v) for v in data['fit']]
    model=Causal();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    rng=np.random.default_rng(762)
    for epoch in range(8):
        model.train();losses=[];order=rng.permutation(len(rows))
        for st in range(0,len(order),24):
            batch=[rows[i] for i in order[st:st+24]]
            a,b,w=[pad_sequence([z[k] for z in batch],batch_first=True) for k in range(3)]
            loss=(nn.functional.binary_cross_entropy_with_logits(model(a),b,reduction='none')*w).sum()/w.sum()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();losses.append(float(loss.detach()))
        emit(event='causal_gru_epoch',epoch=epoch+1,mean_loss=float(np.mean(losses)))
    model.eval()
    def neural(split):
        with torch.inference_mode():
            return [model(tensors(v)[0][None]).sigmoid()[0].numpy() for v in data[split]]
    weights=[]
    for _,labels,_ in data['fit']:
        w=np.ones(len(labels));idx=np.flatnonzero(labels)
        if len(idx):w[idx[idx<idx[0]+7]]=10.
        weights.append(w)
    base=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=762)
    base.fit(x,y,sample_weight=np.concatenate(weights))
    def gate(v):
        return v['false_interrupt_rate']<=.02 and v['echo_only_false_rate']<=.02 and v['event_recall']>=.95 and v['timely_150ms_recall']>=.8 and v['p95_detect_ms'] is not None and v['p95_detect_ms']<=150
    for name,cal,dev in [('matched_hgb',[base.predict_proba(v[0])[:,1] for v in data['cal']],[base.predict_proba(v[0])[:,1] for v in data['dev']]),('causal_gru',neural('cal'),neural('dev'))]:
        grid=[(t,h,evaluate(data['cal'],cal,t,h)) for t in (.2,.3,.4,.5,.6,.7,.8,.9,.93,.95,.97,.98,.99,.995) for h in (1,2,3,4)]
        feasible=[z for z in grid if gate(z[2])]
        t,h,c=max(feasible or grid,key=lambda z:(z[2]['false_interrupt_rate']<=.02,z[2]['echo_only_false_rate']<=.02,z[2]['timely_150ms_recall'],-z[2]['false_interrupt_rate'],-(z[2]['p95_detect_ms'] or 1e9)))
        d=evaluate(data['dev'],dev,t,h)
        emit(experiment='lena_near_end_v6',model=name,threshold=t,hold_frames=h,cal=c,dev=d,quality_gate=bool(feasible and gate(d)),release_eligible=False,scope='causal GRU over 20ms WebRTC and spectral features; same simulated echo and speaker partitions; no physical audio or real AEC')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
