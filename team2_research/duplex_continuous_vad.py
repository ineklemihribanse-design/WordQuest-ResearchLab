"""DuplexLab phase 1: continuous causal VAD without oracle resets; public train only.
Weak clip interiors plus known inserted silences; ambiguous boundaries masked in LOSS,
not removed from sequence. No device or genuine learner boundary claim.
"""
import argparse,collections,hashlib,math,pathlib,time
import numpy as np
from voice_real_pilot import out,counts,download,digest
from stream_scale import stream,decode,partition
def run(work):
    import torch,onnxruntime as ort,webrtcvad
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.manual_seed(762)
    p=work/'silero.onnx';download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',p)
    assert digest(p)=='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    orts=ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider'])
    cap={'fit':640,'cal':160,'dev':160};sp=collections.Counter();coh={s:[] for s in cap};speakers={s:set() for s in cap};seen=set();start=time.monotonic()
    # One sequence per full recording and noise condition, with continuous state
    # through silence, boundaries and speech. 32 ms Silero frames, causal RMS.
    def sequence(x,h,snr):
        n=len(x)//512*512;x=x[:n]
        rng=np.random.default_rng(int(h[:8],16)+(0 if snr is None else snr+100))
        left=int(rng.integers(8,33))*512;right=int(rng.integers(8,33))*512
        y=np.pad(x,(left,right)).astype('float32')
        if snr is not None:
            z=rng.normal(size=len(y)).astype('float32');y+=z*np.sqrt(np.mean(x*x)/max(np.mean(z*z),1e-12))/10**(snr/20)
        y=np.clip(y,-1,1);state=np.zeros((2,1,128),dtype='float32');context=np.zeros(64,dtype='float32');v=[];prev=0.
        w=webrtcvad.Vad(2)
        # 20 ms WebRTC frames, only already arrived frames used at each 32 ms boundary.
        wp=[];cursor=0
        for i in range(0,len(y),512):
            frame=y[i:i+512];prob,state=orts.run(None,{'input':np.concatenate((context,frame))[None,:],'state':state,'sr':np.array(16000,dtype='int64')})
            prob=float(prob.item());context=frame[-64:]
            while cursor+320<=i+512:
                wp.append(float(w.is_speech(np.clip(y[cursor:cursor+320]*32768,-32768,32767).astype('<i2').tobytes(),16000)));cursor+=320
            rms=float(np.log10(np.sqrt(np.mean(frame*frame))+1e-6))
            v.append([prob,prev,float(np.mean(wp[-4:])) if wp else 0.,rms]);prev=prob
        a=left//512;b=a+n//512
        label=np.zeros(len(v),dtype='float32');label[a:b]=1
        mask=np.ones(len(v),dtype=bool)
        for i in (a,b):mask[max(0,i-3):min(len(v),i+3)]=False
        return np.asarray(v,dtype='float32'),label,mask,a,b
    for shard,pq in stream(work,5):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for r in batch.to_pylist():
                sid=str(r['speaker_id']);split=partition(sid)
                if len(coh[split])>=cap[split] or sp[sid]>=cap[split]//8:continue
                d=decode(r)
                if d is None:continue
                x,h=d
                if h in seen or len(x)<16000:continue
                coh[split].append([sequence(x,h,snr) for snr in (None,0,10)])
                seen.add(h);sp[sid]+=1;speakers[split].add(sid)
            if all(len(coh[k])>=cap[k] for k in cap):break
        out(dict(event='continuous_vad_checkpoint',records={k:len(v) for k,v in coh.items()},speakers={k:len(v) for k,v in speakers.items()},elapsed_s=time.monotonic()-start))
        if all(len(coh[k])>=cap[k] for k in cap):break
    assert all(len(coh[s])>=48 and len(speakers[s])>=4 for s in cap),'insufficient speaker coverage'
    assert not any(speakers[a]&speakers[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    def pack(rows):
        length=max(len(r[0]) for r in rows)
        x=np.zeros((len(rows),length,4),dtype='float32');y=np.zeros((len(rows),length),dtype='float32');m=np.zeros((len(rows),length),dtype=bool)
        for i,(z,v,w,a,b) in enumerate(rows):x[i,:len(z)]=z;y[i,:len(z)]=v;m[i,:len(z)]=w
        return tuple(torch.from_numpy(t) for t in (x,y,m))
    data={s:[r for item in rows for r in item] for s,rows in coh.items()}
    class Point(nn.Module):
        def __init__(self):super().__init__();self.l=nn.Linear(4,1)
        def forward(self,x):return self.l(x).squeeze(-1)
    class GRU(nn.Module):
        def __init__(self):super().__init__();self.r=nn.GRU(4,16,batch_first=True);self.l=nn.Linear(16,1)
        def forward(self,x):return self.l(self.r(x)[0]).squeeze(-1)
    class TCN(nn.Module):
        def __init__(self):super().__init__();self.a=nn.Conv1d(4,16,3);self.b=nn.Conv1d(16,16,3,dilation=2);self.c=nn.Conv1d(16,1,1)
        def forward(self,x):
            z=x.transpose(1,2);z=F.relu(self.a(F.pad(z,(2,0))));z=F.relu(self.b(F.pad(z,(4,0))));return self.c(z).squeeze(1)
    def predict(model,rows):
        results=[]
        with torch.inference_mode():
            for i in range(0,len(rows),16):
                batch=rows[i:i+16];x,y,m=pack(batch)
                p=model(x).sigmoid().numpy()
                for j,r in enumerate(batch):results.append(p[j,:len(r[0])])
        return results
    def assess(rows,p,t):
        yy=np.concatenate([r[1][r[2]] for r in rows]);pp=np.concatenate([z[r[2]] for z,r in zip(p,rows)])
        result=counts(yy,pp>=t)
        onset=[];miss=0
        for z,r in zip(p,rows):
            a,b=r[3:];idx=np.flatnonzero(z[a:b]>=t)
            if len(idx):onset.append(int(idx[0])*32)
            else:miss+=1
        result.update(onset_after_inserted_boundary_ms_p95=float(np.percentile(onset,95)) if onset else None,missed_inserted_region=miss)
        return result
    for name,cls in [('point',Point),('gru',GRU),('tcn',TCN)]:
        torch.manual_seed(762);m=cls();optimizer=torch.optim.Adam(m.parameters(),lr=.004);t0=time.monotonic()
        for epoch in range(5):
            m.train()
            for inds in torch.randperm(len(data['fit'])).split(16):
                x,y,w=pack([data['fit'][int(i)] for i in inds]);loss=F.binary_cross_entropy_with_logits(m(x)[w],y[w])
                optimizer.zero_grad();loss.backward();optimizer.step()
            torch.save({'model':m.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch+1,'schema':'continuous-32ms-v1'},work/(name+'.pt'))
        elapsed=time.monotonic()-t0;m.eval()
        cp=predict(m,data['cal']);t0=time.perf_counter();dp=predict(m,data['dev']);compute=time.perf_counter()-t0
        grid=[(float(t),assess(data['cal'],cp,t)) for t in np.linspace(.1,.99,40)]
        ok=[(t,r) for t,r in grid if r['far']<=.05 and r['tp']>=20]
        t,r=max(ok or grid,key=lambda z:z[1]['f1'] or 0)
        for condition,idx in [('all',None),('clean',0),('noise0',1),('noise10',2)]:
            rows=data['dev'] if idx is None else data['dev'][idx::3];p=dp if idx is None else dp[idx::3]
            out(dict(experiment='duplex_continuous_vad',model=name,condition=condition,threshold=t,cal_gate=bool(ok),cal=r,dev=assess(rows,p,t),parameters=sum(p.numel() for p in m.parameters()),train_seconds=elapsed,dev_compute_s=compute,records={k:len(v) for k,v in coh.items()},speakers={k:len(v) for k,v in speakers.items()},scope='weak interiors; synthetic noise; continuous state, no label-informed reset'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
