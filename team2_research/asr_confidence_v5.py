"""Reliability V5: paired frozen ASR confidence & silence hallucination probes.
Actual native read speech; synthetic noise; exact sentence match is only a
development proxy. No learner diagnosis, no use of true reference at inference.
"""
import argparse,pathlib,collections,time
import numpy as np
from voice_real_pilot import out,tokens,distance
from stream_scale import stream,decode,partition
from duplex_pipeline import zipformer
from model_upgrade_queue import model_assets
from reliability_v5 import ece,select_threshold,audit,upper
def run(work):
    import sherpa_onnx as so
    from huggingface_hub import HfApi
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    api=HfApi(token=False);asr=zipformer(work)
    repo='csukuangfj/sherpa-onnx-moonshine-tiny-en-int8';names=['preprocess.onnx','encode.int8.onnx','uncached_decode.int8.onnx','cached_decode.int8.onnx','tokens.txt']
    m,f=model_assets(api,repo,work,names,'Permission is hereby granted')
    secondary=so.OfflineRecognizer.from_moonshine(preprocessor=str(f[names[0]]),encoder=str(f[names[1]]),uncached_decoder=str(f[names[2]]),cached_decoder=str(f[names[3]]),tokens=str(f[names[4]]),num_threads=1,provider='cpu')
    def primary(x):
        s=asr.create_stream();partials=[]
        for j in range(0,len(x),1280):
            s.accept_waveform(16000,x[j:j+1280].astype('float32'))
            while asr.is_ready(s):asr.decode_stream(s)
            z=asr.get_result(s)
            if z.strip() and (not partials or z!=partials[-1]):partials.append(z)
        s.accept_waveform(16000,np.zeros(4800,dtype='float32'));s.input_finished()
        while asr.is_ready(s):asr.decode_stream(s)
        return tokens(asr.get_result(s)),len(partials)
    def other(x):
        s=secondary.create_stream();s.accept_waveform(16000,x.astype('float32'));secondary.decode_stream(s);return tokens(s.result.text)
    caps={'fit':320,'cal':96,'dev':96};sp=collections.Counter();seen=set();data={s:[] for s in caps};groups={s:set() for s in caps}
    for shard,pq in stream(work,5):
        for batch in pq.iter_batches(batch_size=8,columns=['speaker_id','audio','id','text']):
            for r in batch.to_pylist():
                sid=str(r['speaker_id']);s=partition(sid)
                if len(data[s])>=caps[s] or sp[sid]>=caps[s]//8:continue
                d=decode(r);ref=tokens(r['text'])
                if d is None or not ref:continue
                x,h=d
                if h in seen:continue
                rng=np.random.default_rng(int(h[:8],16));condition=int(h[-2:],16)%3
                if condition:
                    noise=rng.normal(size=len(x)).astype('float32')
                    x=np.clip(x+noise*np.sqrt(np.mean(x*x)/max(np.mean(noise*noise),1e-12))/10**((0 if condition==1 else 10)/20),-1,1)
                t=time.perf_counter();a,changes=primary(x);lat=time.perf_counter()-t
                t=time.perf_counter();b=other(x);alt=time.perf_counter()-t
                e=distance(ref,a);f=distance(ref,b)
                blocks=x[:len(x)//320*320].reshape(-1,320)
                feat=[len(x)/16000,len(a),len(a)/(len(x)/16000),changes/(len(x)/16000),float(np.log10(np.sqrt(np.mean(x*x))+1e-6)),float(np.std(np.log10(np.sqrt(np.mean(blocks*blocks,axis=1))+1e-6))),float(np.mean(np.abs(x)>=.99))]
                pair=feat+[len(b),distance(a,b)/max(1,len(a),len(b)),float(a==b),float(not b)]
                data[s].append((feat,pair,int(e==0 and bool(a)),e,f,len(ref),sid,lat,alt));seen.add(h);sp[sid]+=1;groups[s].add(sid)
            if all(len(data[k])>=caps[k] for k in caps):break
        out(dict(event='asr_confidence_checkpoint',records={k:len(v) for k,v in data.items()},speakers={k:len(v) for k,v in groups.items()}))
        if all(len(data[k])>=caps[k] for k in caps):break
    assert all(len(data[s])>=40 and len(groups[s])>=4 for s in caps)
    assert not any(groups[a]&groups[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    def metrics(rows):
        return dict(primary_wer=sum(r[3] for r in rows)/sum(r[5] for r in rows),secondary_wer=sum(r[4] for r in rows)/sum(r[5] for r in rows),primary_exact=float(np.mean([r[2] for r in rows])))
    out(dict(experiment='asr_confidence_baseline',dev=metrics(data['dev']),records={s:len(v) for s,v in data.items()},speakers={s:len(v) for s,v in groups.items()}))
    for mode,ix in [('primary_only',0),('two_model',1)]:
        def pack(s):return np.array([r[ix] for r in data[s]]),np.array([r[2] for r in data[s]]),np.array([r[6] for r in data[s]])
        x,y,g=pack('fit');c,cy,cg=pack('cal');d,dy,dg=pack('dev')
        assert len(set(y))==2
        for name,m in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,random_state=762))]:
            m.fit(x,y);cp=m.predict_proba(c)[:,1];dp=m.predict_proba(d)[:,1]
            grid=np.r_[np.arange(.3,.991,.025),1.01]
            opts=[]
            for t in grid:
                a=cp>=t;n=int(a.sum());e=int((a&(cy==0)).sum())
                if n>=10 and e/n<=.02:opts.append((float(t),n))
            t=max(opts,key=lambda z:z[1])[0] if opts else 1.01
            a=dp>=t;n=int(a.sum());errors=int((a&(dy==0)).sum())
            sel=select_threshold(cy,np.ones(len(cy),int),cp,grid,risk=.02,groups=cg,min_accepted=10)
            aud=audit(dy,np.ones(len(dy),int),dp,sel['threshold'],groups=dg,risk=.02,min_coverage=.8)
            out(dict(experiment='asr_confidence_v5',model=name,mode=mode,threshold=t,point_cal_gate=bool(opts),dev_accepted=n,dev_errors=errors,dev_coverage=n/len(dy),dev_ece=ece(dy,dp),dev_wer=metrics(data['dev'])['primary_wer'],group_risk=sel,group_audit=aud,scope='native read speech; sentence exact-match proxy; two-model mode costs both inferences; no token-level confidence or learner gold',release_eligible=False))
    # No speech in any input: hallucination event rather than WER.
    for kind in ('digital_silence','white_noise'):
        errors=collections.Counter();trials=100
        for i in range(trials):
            length=16000*(1+i%4);x=np.zeros(length,dtype='float32')
            if kind=='white_noise':x=(np.random.default_rng(762+i).normal(size=length)*(.002+.002*(i%10))).astype('float32')
            a,_=primary(x);b=other(x);errors['zipformer']+=bool(a);errors['moonshine']+=bool(b)
        out(dict(experiment='asr_no_speech',kind=kind,trials=trials,nonempty=dict(errors),upper_independent_trial_assumption={k:upper(v,trials) for k,v in errors.items()},scope='synthetic silence/white noise only; not environmental or device false transcript rate'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
