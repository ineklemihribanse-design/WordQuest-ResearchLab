"""AudioQuality V5: train an ASR-preserving filter selector using paired actual
Zipformer inference. Native read speech plus synthetic noise; no real-room gold.
Only raw causal input statistics used; entire recording is an offline proxy.
"""
import argparse,pathlib,collections,time
import numpy as np
from voice_real_pilot import out,tokens,distance
from stream_scale import stream,decode,partition
from duplex_pipeline import zipformer
def run(work):
    import torch
    from df.enhance import init_df,enhance
    from scipy.signal import resample_poly,lfilter
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1);model,state,_=init_df();assert state.sr()==48000
    asr=zipformer(work)
    def recognize(x):
        s=asr.create_stream()
        for j in range(0,len(x),1280):
            s.accept_waveform(16000,x[j:j+1280].astype('float32'))
            while asr.is_ready(s):asr.decode_stream(s)
        s.accept_waveform(16000,np.zeros(4800,dtype='float32'));s.input_finished()
        while asr.is_ready(s):asr.decode_stream(s)
        return tokens(asr.get_result(s))
    caps={'fit':240,'cal':80,'dev':80};sp=collections.Counter();seen=set();data={s:[] for s in caps};groups={s:set() for s in caps}
    for shard,pq in stream(work,5):
        for batch in pq.iter_batches(batch_size=8,columns=['speaker_id','audio','id','text']):
            for r in batch.to_pylist():
                sid=str(r['speaker_id']);s=partition(sid)
                if len(data[s])>=caps[s] or sp[sid]>=caps[s]//8:continue
                d=decode(r);ref=tokens(r['text'])
                if d is None or not ref:continue
                x,h=d
                if h in seen:continue
                rng=np.random.default_rng(int(h[:8],16));condition=int(h[-2:],16)%4
                snr=(-5,0,10)[int(h[-4:-2],16)%3]
                if condition:
                    noise=rng.normal(size=len(x)).astype('float32')
                    if condition==2:noise=lfilter([1.],[1.,-.95],noise).astype('float32')
                    elif condition==3:noise=(.5*noise+np.sin(np.arange(len(x))*2*np.pi*200/16000)).astype('float32')
                    x=x+noise*np.sqrt(np.mean(x*x)/max(np.mean(noise*noise),1e-12))/10**(snr/20)
                    x=(x/max(1.,float(np.max(np.abs(x)))/.98)).astype('float32')
                frames=x[:len(x)//320*320].reshape(-1,320);rms=np.log10(np.sqrt(np.mean(frames*frames,axis=1))+1e-6)
                spec=np.abs(np.fft.rfft(frames*np.hanning(320),axis=1))**2+1e-12
                shape=[float(np.mean(spec[:,i:j].sum(1)/spec.sum(1))) for i,j in ((0,5),(5,20),(20,50),(50,100),(100,161))]
                feature=[len(x)/16000,float(np.mean(rms)),float(np.std(rms)),float(np.percentile(rms,10)),float(np.percentile(rms,90)),float(np.mean(np.signbit(x[1:])!=np.signbit(x[:-1]))),float(np.mean(np.exp(np.log(spec).mean(1))/spec.mean(1)))]+shape
                t=time.perf_counter();raw=recognize(x);raw_s=time.perf_counter()-t
                t=time.perf_counter();y=resample_poly(x,3,1).astype('float32')
                y=enhance(model,state,torch.from_numpy(y[None,:]),pad=True).detach().cpu().numpy().reshape(-1)
                assert len(y)>0 and np.isfinite(y).all()
                filtered=recognize(resample_poly(y,1,3));filtered_s=time.perf_counter()-t
                e=distance(ref,raw);f=distance(ref,filtered)
                data[s].append((feature,int(f<e),e,f,len(ref),raw_s,filtered_s,condition));seen.add(h);sp[sid]+=1;groups[s].add(sid)
            if all(len(data[k])>=caps[k] for k in caps):break
        out(dict(event='filter_router_checkpoint',records={s:len(v) for s,v in data.items()},speakers={s:len(v) for s,v in groups.items()}))
        if all(len(data[k])>=caps[k] for k in caps):break
    assert all(len(data[s])>=40 and len(groups[s])>=4 for s in caps)
    assert not any(groups[a]&groups[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    def pack(s):return np.array([r[0] for r in data[s]]),np.array([r[1] for r in data[s]])
    def metric(rows,dec):
        errors=sum(r[3] if c else r[2] for r,c in zip(rows,dec));w=sum(r[4] for r in rows);lat=[r[6] if c else r[5] for r,c in zip(rows,dec)]
        return dict(records=len(rows),wer=errors/w,filter_rate=float(np.mean(dec)),worse_count=sum(bool(c) and r[3]>r[2] for r,c in zip(rows,dec)),beneficial_count=sum(bool(c) and r[3]<r[2] for r,c in zip(rows,dec)),p95_compute_ms=float(np.percentile(lat,95)*1000))
    for mode,choice in [('raw',False),('always_filter',True)]:
        out(dict(experiment='filter_v5_baseline',mode=mode,dev=metric(data['dev'],[choice]*len(data['dev']))))
    x,y=pack('fit');c,_=pack('cal');d,_=pack('dev')
    if len(set(y))<2:
        out(dict(status='BLOCKED_NO_BENEFICIAL_FILTER_CLASS',release_eligible=False));return
    for name,m in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,class_weight='balanced',random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,random_state=762))]:
        m.fit(x,y);cp=m.predict_proba(c)[:,1];dp=m.predict_proba(d)[:,1]
        opts=[(float(t),metric(data['cal'],cp>=t)) for t in np.r_[np.arange(.2,.991,.025),1.01]]
        ok=[(t,r) for t,r in opts if r['worse_count']==0 and r['beneficial_count']>=3 and r['filter_rate']<=.35]
        t,r=min(ok,key=lambda z:z[1]['wer']) if ok else (1.01,metric(data['cal'],cp>=1.01))
        res=metric(data['dev'],dp>=t);raw=metric(data['dev'],np.zeros(len(dp),dtype=bool))
        out(dict(experiment='filter_selector_v5',model=name,threshold=t,cal_gate=bool(ok),cal=r,dev=res,quality_gate_pass=bool(ok and res['worse_count']==0 and res['wer']<raw['wer']),scope='offline entire raw recording features; synthetic noise; no device or genuine learner claim',release_eligible=False))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
