"""Joint natural learner test of Team2 calibrated linear echo subtraction. Research-only; no physical calibration claim."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.signal import lfilter,correlate,correlation_lags
from learner_boundary_experts import acquire,parse,SPLIT
from ctc_event_hard_negatives import get_model,canonical
from joint_aec_speechlab_v1 import load,aec,pcm,measure
from prompt_free_sequence_v1 import decode,align
from aec_linear_preserve_v2 import calibrated_linear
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
            # Far-only first second is an explicit SIMULATED protocol.
            # Preserve the entire learner recording after this prefix.
            # Native Team2 AEC accepts a maximum of 10 seconds total.
            if len(x)>144000:audit["too_long_with_prefix"]+=1;continue
            prefix=16000
            far=np.resize(far,len(x)+prefix).astype("f")
            target=np.r_[np.zeros(prefix,dtype="f"),x*.6]
            lag=int(rng.choice([480,1120,1760]));h=np.zeros(lag+481);h[lag]=.65;h[lag+160]=.2;h[-1]=.12
            echo=lfilter(h,[1],far).astype("f")
            scale=np.sqrt(power(target[prefix:])/power(echo[prefix:]))
            render=far*scale;echo*=scale
            for changed in (False,True):
                ec=echo.copy()
                if changed:
                    hh=np.zeros(lag+641);hh[lag+80]=.48;hh[lag+240]=.15;hh[-1]=.1
                    k=prefix+len(x)//2;ec[k:]=lfilter(hh,[1],render).astype("f")[k:]
                mix=target+ec
                peak=max(1.,float(np.max(abs(mix)))/.95,float(np.max(abs(render)))/.95)
                t=(target/peak).astype("f");rr=(render/peak).astype("f");mic=(mix/peak).astype("f")
                y=aec(rr,mic);linear,info=calibrated_linear(rr,mic)
                audit["calibration_accepted" if info["calibration_accepted"] else "calibration_bypassed"]+=1
                # Evaluate only the actual annotated utterance; no prefix in
                # the phone decoder. No clean target used in linear fitting.
                t=t[prefix:]
                arms={"original":t,"mixed":mic[prefix:],"aec3":y[prefix:],"linear_frozen":linear[prefix:]}
                for name,v in arms.items():
                    samples=np.frombuffer(pcm(v),dtype="<i2").astype("f")/32768
                    with torch.inference_mode():p=m(**ex(samples,sampling_rate=16000,return_tensors="pt")).logits[0].softmax(-1).numpy()
                    obs=decode(p,tid,blank);ct=counts[(split,str(changed),name)];measure(ref,gg,auto,obs,ct)
                    ct["utterances"]+=1
                    lag_est,corr=estlag(t,v);signal[(split,str(changed),name)].append((lag_est,corr,*metrics(t,v),*metrics(t,shift(v,-lag_est))))
            audit["used"]+=1
            if audit["used"]%24==0:emit("LINEAR_PHONE_PROGRESS",clips=audit["used"])
    for (split,changed,name),ct in counts.items():
        out={}
        for k in ("sub","del","ins"):
            tp=ct[k+"_true"];n=ct[k+"_alerts"];events=ct[k+"_events"];clean=ct[k+"_clean"]
            out[k]=dict(events=events,alerts=n,true=tp,precision=tp/n if n else None,recall=tp/max(1,events),clean_far=ct[k+"_false_clean"]/max(1,clean))
        emit("LINEAR_PHONE_RESULT",split=split,path_changed=changed,arm=name,utterances=ct["utterances"],edits=out,release_approved=False)
    for (split,changed,name),v in signal.items():
        x=np.asarray(v);emit("LINEAR_PHONE_SIGNAL",split=split,path_changed=changed,arm=name,n=len(x),lag_samples_quantiles=np.quantile(x[:,0],[.05,.5,.95]).tolist(),corr_median=float(np.median(x[:,1])),zero_lag_sdr_median=float(np.median(x[:,2])),aligned_sdr_median=float(np.median(x[:,4])),aligned_gain_db_median=float(np.median(x[:,5])))
    for (split,name,deleted),v in slot_signal.items():emit("ALIGN_SLOT",split=split,arm=name,false_deletion=deleted,n=len(v),gain_db_quantiles=np.quantile(v,[.1,.5,.9]).tolist())
    emit("LINEAR_PHONE_TERMINAL",audit=dict(audit),scope="actual Team2 frozen linear calibration on simulated far-only prefix; natural learner phones; stable and shifted echo path, target metrics only, reused dev, no physical device",release_approved=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=8);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    rng=np.random.default_rng(7);x=rng.normal(size=10000).astype("f");assert estlag(x,shift(x,320))[0]==320 and estlag(x,shift(x,-160))[0]==-160
    run(a.work,a.cap)
