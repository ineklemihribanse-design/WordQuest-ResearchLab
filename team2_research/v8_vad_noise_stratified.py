"""V8 SpeechLab: speaker-separated real read speech + injected noise VAD.
Known padding negatives; speech interiors weak positive labels. Not field validation.
No audio, individual labels, or weights are published.
"""
import collections,pathlib,tempfile
import numpy as np
import onnxruntime as ort
from stream_scale import stream,decode,partition,features
from v7_silero_tokenizer_contract import get
from voice_real_pilot import out
CONDITIONS=('clean','noise_0db','noise_10db')
def metrics(y,p,t):
    y=y.astype(bool);p=p>=t
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,recall=tp/max(1,tp+fn),far=fp/max(1,fp+tn),f1=2*tp/max(1,2*tp+fp+fn))
def run(work):
    p=get('src/silero_vad/data/silero_vad.onnx','f3aa68d990e039c19832edc9c04f79e473bf71b3',2204103,work)
    so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
    session=ort.InferenceSession(str(p),sess_options=so,providers=['CPUExecutionProvider'])
    caps={'cal':160,'dev':160};records={k:0 for k in caps};speakers={k:set() for k in caps};seen=set();per=collections.Counter();banks={k:{c:[] for c in CONDITIONS} for k in caps}
    for name,pq in stream(work,4):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for row in batch.to_pylist():
                sid=str(row['speaker_id']);split=partition(sid)
                if split not in caps or records[split]>=caps[split] or per[sid]>=24:continue
                result=decode(row)
                if result is None:continue
                x,h=result
                if h in seen:continue
                f,y=features(x,session)
                assert len(f)==len(y) and len(f)%3==0
                for c,xx,yy in zip(CONDITIONS,np.split(f,3),np.split(y,3)):
                    banks[split][c].append((xx,yy))
                seen.add(h);speakers[split].add(sid);records[split]+=1;per[sid]+=1
            if all(records[k]>=caps[k] for k in caps):break
        out(dict(event='v8_vad_coverage',records=records,speakers={k:len(v) for k,v in speakers.items()}))
        if all(records[k]>=caps[k] for k in caps):break
    assert not speakers['cal']&speakers['dev']
    assert all(records[k]>=64 and len(speakers[k])>=4 for k in caps),'insufficient speaker-disjoint coverage'
    data={s:{c:(np.concatenate([x for x,y in rows]),np.concatenate([y for x,y in rows])) for c,rows in bank.items()} for s,bank in banks.items()}
    for name,col in [('webrtc',0),('silero',1)]:
        def score(split,t):
            return {c:metrics(y,x[:,col],t) for c,(x,y) in data[split].items()}
        grid=[(float(t),score('cal',t)) for t in np.linspace(.05,.99,95)]
        passed=[(t,q) for t,q in grid if all(v['far']<=.05 and v['recall']>=.8 for v in q.values())]
        # If no threshold meets calibration requirements, report best diagnostic,
        # never mark it passed. Select solely on calibration.
        t,cal=max(passed or grid,key=lambda z:min(v['f1'] for v in z[1].values()))
        dev=score('dev',t)
        out(dict(experiment='v8_vad_noise_stratified',model=name,threshold=t,cal=cal,dev=dev,cal_gate=bool(passed),quality_gate_pass=bool(passed and all(v['far']<=.05 and v['recall']>=.8 for v in dev.values())),records=records,speakers={k:len(v) for k,v in speakers.items()},scope='LibriSpeech read speech, weak interior labels, injected white noise; not natural conversation or learner evaluation',release_eligible=False))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
