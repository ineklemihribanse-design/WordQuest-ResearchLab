"""DuplexLab ASR routing: actual paired frozen Moonshine and Parakeet predictions.
Speaker-disjoint train/cal/dev from public LibriSpeech train. Synthetic noisy variants
inherit original group. No source recordings, row predictions or weights exported.
"""
import argparse,collections,pathlib,time,hashlib
import numpy as np
from voice_real_pilot import out,tokens,distance,license_is
from stream_scale import stream,decode,partition
from model_upgrade_queue import model_assets
from streaming_zipformer_queue import verify_file
def run(work):
    import sherpa_onnx as so
    from huggingface_hub import HfApi
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    api=HfApi(token=False)
    repo='csukuangfj/sherpa-onnx-moonshine-tiny-en-int8'
    names=['preprocess.onnx','encode.int8.onnx','uncached_decode.int8.onnx','cached_decode.int8.onnx','tokens.txt']
    m,f=model_assets(api,repo,work,names,'Permission is hereby granted')
    moon=so.OfflineRecognizer.from_moonshine(preprocessor=str(f[names[0]]),encoder=str(f[names[1]]),uncached_decoder=str(f[names[2]]),cached_decoder=str(f[names[3]]),tokens=str(f[names[4]]),num_threads=1,provider='cpu')
    origin=api.model_info('nvidia/parakeet-tdt_ctc-110m',files_metadata=True)
    assert license_is(origin.card_data.license,'cc-by-4.0')
    repo='csukuangfj/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000';p=api.model_info(repo,files_metadata=True)
    f={n:verify_file(api,repo,p,n,work,'model') for n in ('model.onnx','tokens.txt')}
    para=so.OfflineRecognizer.from_nemo_ctc(model=str(f['model.onnx']),tokens=str(f['tokens.txt']),num_threads=1,provider='cpu')
    def infer(model,x):
        t=time.perf_counter();s=model.create_stream();s.accept_waveform(16000,x);model.decode_stream(s);r=tokens(s.result.text);return r,time.perf_counter()-t
    cap={'fit':240,'cal':80,'dev':80};seen=set();sp=collections.Counter();speakers={s:set() for s in cap};data={s:[] for s in cap}
    for name,pq in stream(work,5):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id','text']):
            for row in batch.to_pylist():
                sid=str(row['speaker_id']);s=partition(sid)
                if len(data[s])>=cap[s] or sp[sid]>=cap[s]//8:continue
                d=decode(row);ref=tokens(row['text'] or '')
                if d is None or not ref:continue
                x,h=d
                if h in seen:continue
                rng=np.random.default_rng(int(h[:8],16));condition=int(h[-2:],16)%3
                if condition:
                    noise=rng.normal(size=len(x)).astype('float32');x=np.clip(x+noise*np.sqrt(np.mean(x*x)/max(np.mean(noise*noise),1e-12))/10**((0 if condition==1 else 10)/20),-1,1)
                a,ta=infer(moon,x);b,tb=infer(para,x);ea=distance(ref,a);eb=distance(ref,b)
                # No reference, known artificial SNR, secondary hypothesis, or secondary
                # cost used as gate input. The primary output and causal audio statistics only.
                rms=np.log10(np.sqrt(np.mean(x*x))+1e-6);chunks=x[:len(x)//320*320].reshape(-1,320)
                feat=[len(x)/16000,rms,float(np.std(np.log10(np.sqrt(np.mean(chunks*chunks,axis=1))+1e-6))),len(a),len(a)/(len(x)/16000),float(np.mean(np.abs(x)>=.99)),float(np.mean(np.signbit(x[1:])!=np.signbit(x[:-1]))),float(len(a)==0)]
                data[s].append((feat,int(eb<ea),ea,eb,len(ref),ta,tb));seen.add(h);sp[sid]+=1;speakers[s].add(sid)
            if all(len(data[s])>=cap[s] for s in cap):break
        out(dict(event='router_checkpoint',records={s:len(v) for s,v in data.items()},speakers={s:len(v) for s,v in speakers.items()}))
        if all(len(data[s])>=cap[s] for s in cap):break
    assert all(len(data[s])>=40 and len(speakers[s])>=4 for s in cap),'insufficient speaker coverage'
    assert not any(speakers[a]&speakers[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    def pack(rows):return np.array([r[0] for r in rows]),np.array([r[1] for r in rows])
    def metrics(rows,choose):
        e=sum(r[3] if c else r[2] for r,c in zip(rows,choose));w=sum(r[4] for r in rows)
        lat=[r[5]+(r[6] if c else 0) for r,c in zip(rows,choose)]
        return dict(records=len(rows),wer=e/w,words=w,errors=e,escalation_rate=float(np.mean(choose)),p95_serial_compute_ms=float(np.percentile(lat,95)*1000),mean_serial_compute_ms=float(np.mean(lat)*1000),beneficial_escalations=sum(bool(c) and r[3]<r[2] for r,c in zip(rows,choose)),harmful_escalations=sum(bool(c) and r[3]>r[2] for r,c in zip(rows,choose)))
    for name,choose in [('primary_only',[False]*len(data['dev'])),('always_secondary',[True]*len(data['dev']))]:
        out(dict(experiment='duplex_router_baseline',model=name,dev=metrics(data['dev'],choose),scope='read speech; secondary cost includes primary'))
    x,y=pack(data['fit']);c,_=pack(data['cal']);d,_=pack(data['dev']);assert len(set(y))==2
    for name,m in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,class_weight='balanced',random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,random_state=762)),('mlp',make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,),max_iter=400,random_state=762)))]:
        t0=time.monotonic();m.fit(x,y);elapsed=time.monotonic()-t0;cp=m.predict_proba(c)[:,1];dp=m.predict_proba(d)[:,1]
        options=[(t,metrics(data['cal'],cp>=t)) for t in (.2,.35,.5,.65,.8,.95,1.01)]
        # Escalation budget 35%, threshold selected only on calibration.
        ok=[(t,r) for t,r in options if r['escalation_rate']<=.35]
        t,r=min(ok,key=lambda z:(z[1]['wer'],z[1]['p95_serial_compute_ms']))
        out(dict(experiment='duplex_asr_router',model=name,fit_records=len(x),train_seconds=elapsed,threshold=t,cal=r,dev=metrics(data['dev'],dp>=t),scope='native read speech and synthetic noise; not student verbatim ASR or streaming device timing'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
