"""Temporal VAD research: causal GRU, TCN, pointwise baseline on shared features.
LibriSpeech CC BY 4.0. Known injected padding, weak interior labels, synthetic noise.
No product gate or native-device claim. No raw data/features/weights exported.
"""
import argparse,pathlib,time,hashlib,io,collections
import numpy as np
from voice_real_pilot import out,counts
from stream_scale import stream,decode,partition,features
def run(work):
    import torch,onnxruntime as ort
    from torch import nn
    from torch.nn import functional as F
    from voice_real_pilot import download,digest
    torch.set_num_threads(1);torch.manual_seed(762);np.random.seed(762)
    p=work/'silero.onnx';download('https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx',p)
    assert digest(p)=='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider'])
    cap={'fit':384,'cal':96,'dev':96};coh={k:[] for k in cap};speaker={};seen=set();coverage=collections.Counter();per_speaker=collections.Counter();speaker_sets={k:set() for k in cap};start=time.monotonic()
    for name,pq in stream(work,4):
        for batch in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for r in batch.to_pylist():
                sid=str(r['speaker_id']);split=partition(sid)
                if coverage[split]>=cap[split] or per_speaker[sid]>=cap[split]//4:continue
                result=decode(r)
                if result is None:continue
                x,h=result
                if h in seen:continue
                f,y=features(x,session)
                # Legacy feature rows omit boundary masks, so split each noise condition
                # and its three contiguous regions, never pass state across removed frames.
                assert len(f)%3==0
                for xf,yf in zip(np.split(f,3),np.split(y,3)):
                    for a,b in ((0,2),(2,len(yf)-2),(len(yf)-2,len(yf))):
                        if b<=a:continue
                        # Use previous-frame features already computed on original PCM;
                        # pad sequence and exclude padding from loss.
                        for j in range(a,b,64):
                            z=xf[j:min(j+64,b)];v=yf[j:min(j+64,b)];n=len(v)
                            coh[split].append((np.pad(z,((0,64-n),(0,0))),np.pad(v,(0,64-n)),np.arange(64)<n))
                speaker_sets[split].add(sid);seen.add(h);coverage[split]+=1;per_speaker[sid]+=1
            if all(coverage[k]>=cap[k] for k in cap):break
        out(dict(event='temporal_bank_checkpoint',coverage=dict(coverage),speakers={k:len(v) for k,v in speaker_sets.items()},elapsed_s=time.monotonic()-start))
        if all(coverage[k]>=cap[k] for k in cap):break
    assert all(coverage[k]>=32 and len(speaker_sets[k])>=3 for k in cap),'insufficient distinct speakers after shard scan'
    assert not any(speaker_sets[a]&speaker_sets[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    def pack(rows):
        return tuple(torch.from_numpy(np.stack([r[i] for r in rows])) for i in range(3))
    data={k:pack(v) for k,v in coh.items()}
    for k,(x,y,m) in data.items():np.savez_compressed(work/(k+'.npz'),X=x.numpy(),Y=y.numpy(),M=m.numpy())
    out(dict(event='temporal_coverage',records=dict(coverage),speakers={k:len(v) for k,v in speaker_sets.items()},feature_seconds=time.monotonic()-start))
    class Point(nn.Module):
        def __init__(self):super().__init__();self.l=nn.Linear(5,1)
        def forward(self,x):return self.l(x).squeeze(-1)
    class GRU(nn.Module):
        def __init__(self):super().__init__();self.r=nn.GRU(5,16,batch_first=True);self.l=nn.Linear(16,1)
        def forward(self,x):return self.l(self.r(x)[0]).squeeze(-1)
    class TCN(nn.Module):
        def __init__(self):super().__init__();self.a=nn.Conv1d(5,16,3);self.b=nn.Conv1d(16,16,3,dilation=2);self.c=nn.Conv1d(16,1,1)
        def forward(self,x):
            z=x.transpose(1,2);z=F.relu(self.a(F.pad(z,(2,0))));z=F.relu(self.b(F.pad(z,(4,0))));return self.c(z).squeeze(1)
    x,y,mask=data['fit'];y=y.float()
    for name,cls in [('point',Point),('gru',GRU),('causal_tcn',TCN)]:
        torch.manual_seed(762);m=cls();optimizer=torch.optim.Adam(m.parameters(),lr=.004);t0=time.monotonic()
        for epoch in range(5):
            m.train();order=torch.randperm(len(x))
            for inds in order.split(64):
                logits=m(x[inds].float());w=mask[inds];loss=F.binary_cross_entropy_with_logits(logits[w],y[inds][w]);optimizer.zero_grad();loss.backward();optimizer.step()
        train_s=time.monotonic()-t0
        torch.save({'model':m.state_dict(),'source':'LibriSpeech train development','feature_schema':'legacy-v1 contiguous region windows','epoch':5},work/(name+'.pt'))
        m.eval()
        def predict(split):
            x,y,w=data[split];t0=time.perf_counter()
            with torch.inference_mode():p=torch.cat([m(b.float()).sigmoid() for b in x.split(64)])
            return p[w].numpy(),y[w].numpy(),time.perf_counter()-t0
        cp,cy,_=predict('cal');dp,dy,elapsed=predict('dev')
        grid=[(float(t),counts(cy,cp>=t)) for t in np.linspace(.1,.99,40)]
        good=[(t,r) for t,r in grid if r['far']<=.05 and r['tp']>=20]
        t,r=max(good or grid,key=lambda z:z[1]['f1'] or 0)
        out(dict(experiment='temporal_vad_'+name,train_s=train_s,parameters=sum(p.numel() for p in m.parameters()),threshold=t,cal_gate=bool(good),cal=r,dev=counts(dy,dp>=t),dev_batch_compute_s=elapsed,coverage=dict(coverage),scope='weak region labels and synthetic noise; reset at region boundaries, not continuous field validation'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
