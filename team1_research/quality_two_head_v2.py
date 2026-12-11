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
        # All eligible slots, no negative downsampling;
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
        selected=pos+neg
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

def detector_feature(z):
    # Candidate-independent event evidence: summarize competing paths before
    # selecting a phone, so detection and identity learning are separate.
    if z is None:return None
    cand,x,raw=z;ix=np.argsort(-raw,kind="stable")
    top=x[ix[0]];second=x[ix[min(1,len(ix)-1)]]
    v=np.r_[top,second,np.mean(x,0),np.std(x,0),len(cand)]
    assert np.isfinite(v).all()
    return v.astype("f")
def worst_threshold(packs,far=.002):
    # A shared threshold must meet EACH calibration condition's clean FAR.
    # No inference-time oracle condition, and no dev threshold selection.
    bounds=[]
    for m,(q,e,t,c,s,part) in packs.items():
        mask=(part=="cal")&c
        if not mask.any():return np.inf
        vals=np.sort(q[mask&np.isfinite(q)])[::-1]
        allowed=int(np.floor(far*mask.sum()))
        bounds.append(float(np.nextafter(vals[allowed],np.inf)) if len(vals)>allowed else -np.inf)
    return max(bounds)
def train(kind,banks,qs,groups):
    parts=np.array([SPLIT[s] for s in groups]);f=np.flatnonzero(parts=="fit");c=np.flatnonzero(parts=="cal");d=np.flatnonzero(parts=="dev")
    assert not set(groups[f])&set(groups[c]) and not set(groups[f])&set(groups[d])
    modes=list(banks)
    # Same four conditions in each speaker split, no mode string input.
    F=[];Y=[];W=[];Q=[];R=[]
    for m in modes:
        rows=[r for r in banks[m] if SPLIT[r[0]]=="fit" and r[4] is not None]
        F.append(np.stack([detector_feature(r[4]) for r in rows]))
        Q.append(np.stack([qs[m][r[5]] for r in rows]))
        Y.append(np.array([r[1] for r in rows],bool))
        W.append(np.array([1. if m=="original" else .5 for r in rows]))
        R.extend([r[:5] for r in rows if r[1]])
    F=np.concatenate(F);Q=np.concatenate(Q);Y=np.concatenate(Y);W=np.concatenate(W)
    assert len(np.unique(Y))==2
    # Separate event model; equal natural labels across augmentation.
    models=[]
    for name,X in (("event_only",F),("event_with_quality",np.c_[F,Q])):
        h=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=24,l2_regularization=5,random_state=762)
        h.fit(X,Y,sample_weight=W*np.where(Y,3.,1.));models.append((name,h))
    del F,Q,Y,W
    ranker=None
    if kind!="del":
        # Only event-positive fit slots teach phone identity. The detector is
        # the separate answer to whether any event exists at this slot.
        X,Y,W,support=fit_bank(R,kind,762)
        assert len(np.unique(Y))==2
        ranker=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=20,l2_regularization=5,random_state=762).fit(X,Y,sample_weight=W)
        emit("TWO_HEAD_RANK_SUPPORT",kind=kind,support=support)
        del X,Y,W
    allpack={k:{} for k in ("event_raw_rank","event_quality_raw_rank","event_learned_rank","event_quality_learned_rank","event_quality_product","event_quality_margin")}
    for m in modes:
        rows=[r for r in banks[m] if SPLIT[r[0]]!="fit"]
        S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool);C=np.array([r[3] for r in rows],bool);Y=np.array([r[2] for r in rows])
        part=np.array([SPLIT[s] for s in S]);V=np.array([r[4] is not None for r in rows]);ix=np.flatnonzero(V)
        z=np.stack([detector_feature(rows[i][4]) for i in ix]);qq=np.stack([qs[m][rows[i][5]] for i in ix])
        det=np.full(len(rows),-np.inf);qual=det.copy()
        det[ix]=models[0][1].predict_proba(z)[:,1];qual[ix]=models[1][1].predict_proba(np.c_[z,qq])[:,1]
        raw=predict([r[:5] for r in rows]);learned=predict([r[:5] for r in rows],ranker) if ranker else raw
        def extract(pred):
            e=T&np.array([p is not None and p[0][0]==y for p,y in zip(pred,Y)])
            p=np.array([v[1][0] if v is not None else 0. for v in pred])
            margin=np.array([v[1][0]-v[1][1] if v is not None and len(v[1])>1 else 1. for v in pred])
            return e,p,margin
        er,_,_=extract(raw);el,pr,margin=extract(learned)
        if kind=="del":pr=np.ones(len(rows));margin=np.ones(len(rows))
        for name,score,ex in (("event_raw_rank",det,er),("event_quality_raw_rank",qual,er),("event_learned_rank",det,el),("event_quality_learned_rank",qual,el),("event_quality_product",np.where(V,qual*np.maximum(pr,1e-8),-np.inf),el),("event_quality_margin",np.where(V,qual*np.maximum(margin,1e-8),-np.inf),el)):
            allpack[name][m]=(score,ex,T,C,S,part)
        emit("TWO_HEAD_CEILING",kind=kind,condition=m,raw=float(er[part=="dev"].sum()/max(1,T[part=="dev"].sum())),learned=float(el[part=="dev"].sum()/max(1,T[part=="dev"].sum())))
    for arm,packs in allpack.items():
        for far in (.002,.01):
            tmin=worst_threshold(packs,far)
            # One common threshold, satisfying all condition-specific FAR
            # budgets on calibration. Pooled frontier remains diagnostic,
            # not a release policy, and recall is not a quality approval.
            cv=[tuple(r[x[5]=="cal"] for r in x[:5]) for x in packs.values()]
            cc=[np.concatenate([r[i] for r in cv]) for i in range(5)]
            cc[0]=np.where(cc[0]>=tmin,cc[0],-np.inf)
            gate,front=choose(*cc,goal=.95,far=far)
            for label,policy in (("precision_frontier",gate),("far_frontier",front)):
                threshold=policy[0] if policy else np.inf
                for m,x in packs.items():
                    cal=stats(*[r[x[5]=="cal"] for r in x[:5]],threshold)
                    dev=stats(*[r[x[5]=="dev"] for r in x[:5]],threshold)
                    assert cal["clean_far"]<=far+1e-12
                    emit("TWO_HEAD_RESULT",kind=kind,arm=arm,condition=m,far=far,policy=label,threshold=threshold if np.isfinite(threshold) else None,cal=cal,dev=dev,release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--kind",choices=("sub","del","ins"),required=True);ap.add_argument("--cap",type=int,default=24);ap.add_argument("--work",type=Path,required=True);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    x=np.sin(np.arange(16000)*.03).astype("f")*.1
    for m in ("original","noise","echo_proxy","clip"):
        z=corrupt(x,m,np.random.default_rng(1));assert z.shape==x.shape and np.isfinite(quality(z)).all()
    banks,q,sp=collect(a.work,a.cap,a.kind);train(a.kind,banks,q,sp)
    emit("TWO_HEAD_TERMINAL",kind=a.kind,scope="all eligible slots, natural labels, paired channel corruption, separate detection and identity heads, worst-condition calibration, reused dev, research only",release_approved=False)
