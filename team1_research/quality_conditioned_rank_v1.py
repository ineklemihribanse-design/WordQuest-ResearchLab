"""Matched natural learner recordings with controlled channel corruption.
No oracle corruption labels in model inputs; no device or AEC performance claim.
L2-ARCTIC CC BY-NC research only, no weights/audio/rows exported."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly,lfilter
from sklearn.ensemble import HistGradientBoostingClassifier
from learner_boundary_experts import acquire,parse,SPLIT
from ctc_event_hard_negatives import get_model,canonical
from all_candidate_rank_v5 import candidates,fit_bank,predict
from boundary_edit_specialists_v2 import selftest
from decisionlab_score_audit import choose,stats
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def corrupt(x,mode,rng):
    if mode=="original":return x.copy()
    if mode=="noise":
        n=lfilter([1.],[1.,-.85],rng.normal(size=len(x)))
        snr=float(rng.choice([0,5,10,15]))
        y=x+n*(np.sqrt(np.mean(x*x)+1e-9)/max(np.sqrt(np.mean(n*n)),1e-9))*10**(-snr/20)
    elif mode=="echo_proxy":
        # Delayed self-copy is a reverberation/channel proxy, not actual
        # render-stream echo or a measurement of Team2 AEC3.
        lag=int(rng.choice([480,960,1600]));y=x.copy();y[lag:]+=float(rng.choice([.4,.7,1.]))*x[:-lag]
    elif mode=="clip":
        y=np.clip(x*float(rng.choice([3.,5.,8.])), -1.,1.)
    else:raise ValueError(mode)
    return np.clip(y,-1.,1.).astype("f")
def quality(x):
    # Observable waveform-only evidence; no mode, gold label or original
    # waveform in the inference features. Noise estimate is a proxy.
    n=len(x)//320
    a=x[:n*320].reshape(n,320)
    rms=np.sqrt(np.mean(a*a,1)+1e-9)
    q=np.quantile(rms,[.1,.25,.5,.75,.9])
    power=np.mean(abs(np.fft.rfft(a*np.hanning(320),axis=1))**2,0)+1e-12
    flat=np.exp(np.mean(np.log(power)))/np.mean(power)
    ac=[]
    for k in (80,160,320,480,960,1600):
        ac.append(np.dot(x[:-k],x[k:])/max(np.dot(x,x),1e-9) if len(x)>k else 0.)
    z=np.r_[np.log(q+1e-8),np.log((q[-1]+1e-8)/(q[0]+1e-8)),np.mean(abs(x)>=.995),np.mean(rms<.005),flat,ac,np.mean(np.diff(np.signbit(x)))]
    return z.astype("f")
def collect(work,cap,kind):
    ex,m,tid,blank,st,rf=get_model()
    modes=("original","noise","echo_proxy","clip");banks={k:[] for k in modes};qs={k:[] for k in modes};groups=[];seen={};audit=collections.Counter();rng=np.random.default_rng(762)
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"));matched=canonical(gold,auto)
        if matched is None or not auto:audit["unmatched"]+=1;continue
        ref,gaps=matched;h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("duplicate across speakers")
            continue
        seen[h]=sp;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
        x=x.astype("f")/32768
        if sr!=16000:
            d=math.gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        # All known natural errors plus a reproducible sample of other slots;
        # same positions in every condition, so comparisons are paired.
        pos=[];neg=[]
        for i in (range(1,len(ref)) if kind=="ins" else range(len(ref))):
            if kind=="ins":
                gs=gaps[i]
                if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                event=bool(gs);y=gs[0] if gs else -1;clean=not gs
            else:
                r=ref[i]
                if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
                event=r[3]==("deletion" if kind=="del" else "substitution");y=r[2] if event and kind=="sub" else -1;clean=r[3]=="none"
            row=(i,event,y,clean);(pos if event else neg).append(row)
        selected=pos+[neg[j] for j in rng.choice(len(neg),min(10,len(neg)),replace=False)] if neg else pos
        if not selected:continue
        for mode in modes:
            y=corrupt(x,mode,rng);q=quality(y);qs[mode].append(q)
            with torch.inference_mode():lp=m(**ex(y,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
            t=(np.arange(len(lp))*st+(rf-1)/2)/16000
            for i,event,actual,clean in selected:
                banks[mode].append((sp,event,actual,clean,candidates(lp,t,auto,i,kind,tid,blank),len(groups)))
        groups.append(sp);audit["used"]+=1
        if (n+1)%48==0:emit("QUALITY_PROGRESS",kind=kind,clips=n+1,used=len(groups))
    emit("QUALITY_BANK",kind=kind,audit=dict(audit),rows=len(banks["original"]),speaker_count=len(set(groups)))
    return banks,qs,np.array(groups)
def train(kind,banks,qs,groups):
    parts=np.array([SPLIT[s] for s in groups]);f=np.flatnonzero(parts=="fit");c=np.flatnonzero(parts=="cal");d=np.flatnonzero(parts=="dev")
    assert not set(groups[f])&set(groups[c]) and not set(groups[f])&set(groups[d])
    modes=list(banks)
    quality_x=np.concatenate([np.stack(qs[m])[f] for m in modes]);quality_y=np.concatenate([np.full(len(f),m!="original") for m in modes])
    qmodel=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,l2_regularization=5,random_state=762).fit(quality_x,quality_y)
    qprob={m:qmodel.predict_proba(np.stack(qs[m]))[:,1] for m in modes}
    # Compare a fixed fit-only detector against multi-condition augmentation.
    fitrows=[r[:5] for r in banks["original"] if SPLIT[r[0]]=="fit"]
    X,Y,W,sup=fit_bank(fitrows,kind,762)
    assert len(np.unique(Y))==2
    a=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=20,l2_regularization=5,random_state=762).fit(X,Y,sample_weight=W)
    del X,Y,W
    data=[]
    for k,m in enumerate(modes):
        rows=[r[:5] for r in banks[m] if SPLIT[r[0]]=="fit"]
        X,Y,W,_=fit_bank(rows,kind,762+k);data.append((X,Y,W*(1. if m=="original" else .5)))
    X,Y,W=(np.concatenate([v[i] for v in data]) for i in range(3));del data
    b=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=20,l2_regularization=5,random_state=762).fit(X,Y,sample_weight=W)
    del X,Y,W
    # Quality gate threshold selected only on original calibration recordings:
    # retain at least 90% of original recordings. Original != verified clean.
    qt=float(np.quantile(qprob["original"][c],.90))
    for m in modes:
        emit("QUALITY_GATE_SUPPORT",kind=kind,condition=m,cal_retained=float((qprob[m][c]<=qt).mean()),dev_retained=float((qprob[m][d]<=qt).mean()),threshold=qt)
    for arm,model,gated in (("original_fit",a,False),("original_fit_quality_gate",a,True),("augmented_fit",b,False),("augmented_fit_quality_gate",b,True)):
        packs={}
        for m in modes:
            rows=[r for r in banks[m] if SPLIT[r[0]]!="fit"]
            pred=predict([r[:5] for r in rows],model)
            S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool);C=np.array([r[3] for r in rows],bool)
            E=T&np.array([p is not None and p[0][0]==r[2] for r,p in zip(rows,pred)])
            score=np.array([p[1][0] if p is not None else -np.inf for p in pred])
            if gated:score[qprob[m][[r[5] for r in rows]]>qt]=-np.inf
            split=np.array([SPLIT[s] for s in S])
            packs[m]=(score,E,T,C,S,split)
        # Pooled calibration (four paired conditions; not independent records).
        v=[tuple(x[0:5][i][x[5]=="cal"] for i in range(5)) for x in packs.values()]
        cc=[np.concatenate([r[i] for r in v]) for i in range(5)]
        gate,front=choose(*cc,goal=.95,far=.002)
        for name,policy in (("strict",gate),("frontier",front)):
            for m,x in packs.items():
                ds=[r[x[5]=="dev"] for r in x[:5]]
                emit("QUALITY_RESULT",kind=kind,arm=arm,policy=name,condition=m,cal=policy[1] if policy else None,dev=stats(*ds,policy[0] if policy else np.inf),release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--kind",choices=("sub","del","ins"),required=True);ap.add_argument("--cap",type=int,default=24);ap.add_argument("--work",type=Path,required=True);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    x=np.sin(np.arange(16000)*.03).astype("f")*.1
    for m in ("original","noise","echo_proxy","clip"):
        z=corrupt(x,m,np.random.default_rng(1));assert z.shape==x.shape and np.isfinite(quality(z)).all()
    banks,q,sp=collect(a.work,a.cap,a.kind);train(a.kind,banks,q,sp)
    emit("QUALITY_TERMINAL",kind=a.kind,scope="paired controlled channel corruption; sampled negatives, reused speaker dev, not population FAR, no physical AEC3 or Android measurement",release_approved=False)
