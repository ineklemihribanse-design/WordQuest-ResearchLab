"""Paired AEC3 attenuation vs time shift diagnostic. Research-only.
Oracle target used ONLY for diagnostic alignment and signal comparisons,
not deployable correction. No audio, identifiers or learned weights exported."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.signal import lfilter,correlate,correlation_lags
from learner_boundary_experts import acquire,parse,SPLIT
from ctc_event_hard_negatives import get_model,canonical
from joint_aec_speechlab_v1 import load,aec,pcm,measure
from prompt_free_sequence_v1 import decode,align
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def shift(x,lag):
    y=np.zeros_like(x)
    if lag>0:y[lag:]=x[:-lag]
    elif lag<0:y[:lag]=x[-lag:]
    else:y[:]=x
    return y
def estlag(x,y,limit=1920):
    c=correlate(y,x,mode="full",method="fft");lags=correlation_lags(len(y),len(x))
    ix=np.flatnonzero(abs(lags)<=limit);j=ix[np.argmax(abs(c[ix]))]
    return int(lags[j]),float(abs(c[j])/max(np.linalg.norm(x)*np.linalg.norm(y),1e-9))
def power(x):return float(np.mean(x*x))+1e-10
def metrics(target,y):
    alpha=float(np.dot(target,y)/max(np.dot(target,target),1e-10))
    return 10*np.log10(power(alpha*target)/power(y-alpha*target)),20*np.log10(max(abs(alpha),1e-6))
def run(work,cap):
    ex,m,tid,blank,st,rf=get_model();pool=collections.defaultdict(list);audit=collections.Counter();seen={}
    for g,a,w,sp in acquire(work,cap):
        au=parse(a.read_text(encoding="utf-8-sig"));go=parse(g.read_text(encoding="utf-8-sig"));z=canonical(go,au)
        if z is None or not au or any(v[1]<0 for v in au):audit["unmatched"]+=1;continue
        digest=hashlib.sha256(w.read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[digest]=sp;x=load(w)
        if x is None or au[-1][5]>len(x)/16000+.02:audit["audio_excluded"]+=1;continue
        pool[SPLIT[sp]].append((sp,x,au,*z))
    rng=np.random.default_rng(381);counts=collections.defaultdict(collections.Counter);signal=collections.defaultdict(list);slot_signal=collections.defaultdict(list)
    for split,rs in pool.items():
        assert len({r[0] for r in rs})>=3
        for i,(sp,x,auto,ref,gg) in enumerate(rs):
            far=next(rs[j%len(rs)][1] for j in range(i+1,i+len(rs)) if rs[j%len(rs)][0]!=sp)
            far=np.resize(far,len(x)).astype("f")
            lag=int(rng.choice([480,1120,1760]));h=np.zeros(lag+481);h[lag]=.65;h[lag+160]=.2;h[-1]=.12
            echo=lfilter(h,[1],far).astype("f")
            target=x*.6;scale=np.sqrt(power(target)/power(echo));render=far*scale;mix=target+echo*scale
            peak=max(1.,float(np.max(abs(mix)))/.95,float(np.max(abs(render)))/.95)
            target=(target/peak).astype("f");render=(render/peak).astype("f");mic=(mix/peak).astype("f")
            y=aec(render,mic)
            lag_est,corr=estlag(target,y)
            aligned=shift(y,-lag_est)
            # Oracle diagnostic controls: pure time-shift without cancellation,
            # and shift-compensated AEC. No production algorithm uses target.
            arms={"original":target,"mixed":mic,"aec3":y,"oracle_aligned_aec3":aligned,"shift_only_control":shift(target,lag_est)}
            # Global gain-normalization control: the feature extractor may itself
            # normalize amplitude. Compare separately rather than assume benefit.
            ratio=np.sqrt(power(target)/power(aligned))
            arms["oracle_aligned_gain"]=np.clip(aligned*min(4.,ratio),-1,1)
            signal[split].append((lag_est,corr,*metrics(target,y),*metrics(target,aligned)))
            for name,v in arms.items():
                samples=np.frombuffer(pcm(v),dtype="<i2").astype("f")/32768
                with torch.inference_mode():p=m(**ex(samples,sampling_rate=16000,return_tensors="pt")).logits[0].softmax(-1).numpy()
                obs=decode(p,tid,blank);ct=counts[(split,name)];slots,gaps=measure(ref,gg,auto,obs,ct)
                ct["utterances"]+=1
                if name in ("aec3","oracle_aligned_aec3"):
                    for j,r in enumerate(ref):
                        if r[3]!="none":continue
                        lo,hi=auto[j][4:6];a=max(0,int(lo*16000));b=min(len(v),int(hi*16000))
                        if b-a<160:continue
                        xx=target[a:b];yy=v[a:b]
                        if power(xx)<1e-7:continue
                        # Local aligned projection gain; target used only for
                        # post-hoc explanation, not as detector features.
                        _,gain=metrics(xx,yy)
                        slot_signal[(split,name,slots[j] is None)].append(gain)
            audit["used"]+=1
            if audit["used"]%24==0:emit("ALIGN_PROGRESS",clips=audit["used"])
    for (split,name),ct in counts.items():
        out={}
        for k in ("sub","del","ins"):
            tp=ct[k+"_true"];n=ct[k+"_alerts"];events=ct[k+"_events"];clean=ct[k+"_clean"]
            out[k]=dict(events=events,alerts=n,true=tp,precision=tp/n if n else None,recall=tp/max(1,events),clean_far=ct[k+"_false_clean"]/max(1,clean))
        emit("ALIGN_RESULT",split=split,arm=name,utterances=ct["utterances"],edits=out,release_approved=False)
    for split,v in signal.items():
        x=np.asarray(v);emit("ALIGN_SIGNAL",split=split,n=len(x),lag_samples_quantiles=np.quantile(x[:,0],[.05,.5,.95]).tolist(),corr_median=float(np.median(x[:,1])),zero_lag_sdr_median=float(np.median(x[:,2])),aligned_sdr_median=float(np.median(x[:,4])),aligned_gain_db_median=float(np.median(x[:,5])))
    for (split,name,deleted),v in slot_signal.items():emit("ALIGN_SLOT",split=split,arm=name,false_deletion=deleted,n=len(v),gain_db_quantiles=np.quantile(v,[.1,.5,.9]).tolist())
    emit("ALIGN_TERMINAL",audit=dict(audit),scope="natural learner audio + simulated playback; oracle alignment/gain diagnostic controls only, not inference method; global lag cannot explain all local distortion; reused dev, no physical device",release_approved=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=8);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    rng=np.random.default_rng(7);x=rng.normal(size=10000).astype("f");assert estlag(x,shift(x,320))[0]==320 and estlag(x,shift(x,-160))[0]==-160
    run(a.work,a.cap)
