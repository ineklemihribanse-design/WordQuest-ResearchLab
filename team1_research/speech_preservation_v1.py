"""Joint Speech Preservation Lab: paired waveform blends and dual-path
slot evidence. Actual Team2 AEC3, natural human labels, simulated echo.
No clean target, true echo strength or human labels in inference features.
CC BY-NC research only; no model/audio/row export."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingClassifier
from learner_boundary_experts import acquire,parse,SPLIT
from ctc_event_hard_negatives import get_model,canonical
from prompt_free_sequence_v1 import decode,align
from joint_aec_speechlab_v1 import load,aec,pcm
from decisionlab_score_audit import choose,stats
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
MODES=("mixed","aec3","blend25","blend50")
def powr(x):return float(np.mean(x*x))+1e-10
def sdr(target,x):
    # Evaluation only; zero-lag target fidelity, not a perceptual score.
    a=float(np.dot(target,x)/max(np.dot(target,target),1e-10))
    return float(10*np.log10(powr(a*target)/powr(x-a*target)))
def infer(m,ex,x,tid,blank,auto,st,rf):
    samples=np.frombuffer(pcm(x),dtype="<i2").astype("f")/32768
    with torch.inference_mode():p=m(**ex(samples,sampling_rate=16000,return_tensors="pt")).logits[0].softmax(-1).numpy()
    obs=decode(p,tid,blank);ss,gs=align([r[1] for r in auto],obs)
    t=(np.arange(len(p))*st+(rf-1)/2)/16000
    return ss,gs,p,t
def slot(kind,i,auto,z,tid,blank):
    ss,gs,p,t=z;expected=auto[i][1]
    if kind=="ins":
        g=gs[i];alt=g[0][0] if len(g)==1 else -2
        strength=g[0][3] if len(g)==1 else 0.;count=len(g)
        pivot=(auto[i-1][5]+auto[i][4])/2;lo,hi=pivot-.05,pivot+.05
        proposed=alt>=0
    else:
        v=ss[i];count=int(v is not None);strength=v[3] if v else 0.
        alt=v[0] if v else -2;lo,hi=auto[i][4:6]
        proposed=alt>=0 and alt!=expected if kind=="sub" else v is None
        if kind=="del":alt=-1
    j=np.flatnonzero((t>=max(0,lo-.025))&(t<=hi+.025))
    if not len(j):j=np.array([int(np.argmin(abs(t-(lo+hi)/2)))])
    q=p[j];p39=q[:,tid]
    f=np.r_[p39.mean(0),p39.max(0),q[:,blank].mean(),strength,count,float(proposed),np.log(max(hi-lo,.005)),np.eye(39)[expected],np.eye(41)[alt+2]]
    return int(alt),bool(proposed),float(1-strength if kind=="del" else strength),f.astype("f")
def collect(work,cap):
    ex,m,tid,blank,st,rf=get_model();pool=collections.defaultdict(list);seen={};audit=collections.Counter()
    for g,a,w,sp in acquire(work,cap):
        au=parse(a.read_text(encoding="utf-8-sig"));go=parse(g.read_text(encoding="utf-8-sig"));z=canonical(go,au)
        if z is None or not au or any(v[1]<0 for v in au):audit["unmatched"]+=1;continue
        h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[h]=sp;x=load(w)
        if x is None or au[-1][5]>len(x)/16000+.02:audit["audio_excluded"]+=1;continue
        pool[SPLIT[sp]].append((sp,x,au,*z))
    rng=np.random.default_rng(762);rows={k:[] for k in ("sub","del","ins")};fidelity=collections.defaultdict(list)
    for split,rs in pool.items():
        assert len({r[0] for r in rs})>=3
        for i,(sp,x,auto,ref,gg) in enumerate(rs):
            far=next(rs[j%len(rs)][1] for j in range(i+1,i+len(rs)) if rs[j%len(rs)][0]!=sp)
            far=np.resize(far,len(x)).astype("f")
            delay=int(rng.choice([480,1120,1760]));h=np.zeros(delay+481);h[delay]=.65;h[delay+160]=.20;h[-1]=.12
            echo=lfilter(h,[1],far).astype("f")
            for ser in (-5,5):
                target=x*.6;scale=np.sqrt(powr(target)/powr(echo))*10**(-ser/20)
                render=far*scale;mixture=target+echo*scale
                peak=max(1.,float(np.max(abs(mixture)))/.95,float(np.max(abs(render)))/.95)
                target=target/peak;render=(render/peak).astype("f");mic=(mixture/peak).astype("f")
                clean=aec(render,mic)
                signals=(mic,clean,.25*mic+.75*clean,.5*mic+.5*clean)
                zz=[infer(m,ex,v,tid,blank,auto,st,rf) for v in signals]
                for mode,v in zip(MODES,signals):fidelity[(split,ser,mode)].append(sdr(target,v))
                for kind in rows:
                    for j in (range(1,len(ref)) if kind=="ins" else range(len(ref))):
                        if kind=="ins":
                            g=gg[j]
                            if len(g)>1 or (g and g[0]<0) or any(ref[k][3]=="unknown" for k in (j-1,j)):continue
                            event=bool(g);truth=g[0] if g else -1;valid_clean=not event
                        else:
                            r=ref[j]
                            if r[3] not in ("none","substitution","deletion"):continue
                            event=r[3]==("substitution" if kind=="sub" else "deletion")
                            truth=r[2] if event and kind=="sub" else -1;valid_clean=r[3]=="none"
                        slots=[slot(kind,j,auto,v,tid,blank) for v in zz]
                        alt=np.array([v[0] for v in slots]);proposed=np.array([v[1] for v in slots],bool);score=np.array([v[2] for v in slots])
                        # One feature vector for every proposed candidate,
                        # using evidence of all paths (not oracle SER/target).
                        base=np.concatenate([v[3] for v in slots]+[np.array([np.log(powr(mic)),np.log(powr(clean)),np.log(powr(render)),np.log(powr(clean)/powr(mic))],dtype="f")])
                        opts=[]
                        for candidate in sorted(set(alt[proposed])):
                            agrees=proposed&(alt==candidate)
                            z=np.r_[base,np.eye(41)[candidate+2],agrees.astype("f"),float(agrees.sum())].astype("f")
                            opts.append((int(candidate),z))
                        rows[kind].append((sp,ser,event,truth,valid_clean,alt,proposed,score,opts))
                audit["paired_conditions"]+=1
            audit["clips"]+=1
            if audit["clips"]%24==0:emit("PRESERVE_PROGRESS",clips=audit["clips"])
    for (split,ser,mode),v in fidelity.items():emit("PRESERVE_FIDELITY",split=split,ser=ser,mode=mode,median_zero_lag_si_sdr=float(np.median(v)),n=len(v))
    emit("PRESERVE_BANK",audit=dict(audit),slots={k:len(v) for k,v in rows.items()})
    return rows
def threshold_floor(q,C,part,ser,far):
    floors=[]
    for v in np.unique(ser):
        mask=C&(part=="cal")&(ser==v)
        if not mask.any():return np.inf
        z=np.sort(q[mask&np.isfinite(q)])[::-1];allowed=int(np.floor(far*mask.sum()))
        floors.append(float(np.nextafter(z[allowed],np.inf)) if len(z)>allowed else -np.inf)
    return max(floors)
def train(rows):
    for kind,r in rows.items():
        S=np.array([v[0] for v in r]);ser=np.array([v[1] for v in r]);T=np.array([v[2] for v in r],bool);Y=np.array([v[3] for v in r]);C=np.array([v[4] for v in r],bool);part=np.array([SPLIT[s] for s in S]);A=np.stack([v[5] for v in r]);P=np.stack([v[6] for v in r]);Q=np.stack([v[7] for v in r])
        f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")];assert not set(S[f])&set(S[d]) and not set(S[f])&set(S[c])
        X=[];y=[]
        for i in f:
            for a,z in r[i][8]:X.append(z);y.append(bool(T[i] and a==Y[i]))
        learned=np.full(len(r),-np.inf);la=np.full(len(r),-2)
        emit("PRESERVE_FIT_SUPPORT",kind=kind,candidates=len(y),positive=sum(y),negative=len(y)-sum(y))
        # A candidate-free or single-class cohort is evidence of a ceiling,
        # not a successful classifier. Keep all negatives and report null gate.
        if len(set(y))==2:
            m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=24,l2_regularization=5,random_state=762).fit(np.stack(X),np.array(y),sample_weight=np.where(y,3.,1.))
            for batch in np.array_split(np.r_[c,d],max(1,math.ceil((len(c)+len(d))/512))):
                feats=[z for i in batch for a,z in r[i][8]]
                if not feats:continue
                p=m.predict_proba(np.stack(feats))[:,1];start=0
                for i in batch:
                    opts=r[i][8];n=len(opts)
                    if n:
                        j=int(np.argmax(p[start:start+n]));learned[i]=p[start+j];la[i]=opts[j][0]
                    start+=n
        else:
            emit("PRESERVE_UNTRAINABLE",kind=kind,reason="single_class_or_no_candidate",release_approved=False)
        del X,y
        arms=[(mode,np.where(P[:,j],Q[:,j],-np.inf),A[:,j]) for j,mode in enumerate(MODES)]
        agree=P[:,0]&P[:,1]&(A[:,0]==A[:,1])
        arms.append(("raw_aec_agreement",np.where(agree,np.minimum(Q[:,0],Q[:,1]),-np.inf),A[:,0]))
        arms.append(("dual_path_verifier",learned,la))
        for name,q,alt in arms:
            exact=T&(alt==Y)&np.isfinite(q)
            # report unthresholded candidate coverage and strict calibrated results.
            emit("PRESERVE_RAW",kind=kind,arm=name,dev=stats(q[d],exact[d],T[d],C[d],S[d],-np.inf))
            for far in (.002,.01,.05):
                floor=threshold_floor(q,C,part,ser,far);calq=np.where(q[c]>=floor,q[c],-np.inf)
                gate,front=choose(calq,exact[c],T[c],C[c],S[c],goal=.95,far=far)
                for label,policy in (("precision_gate",gate),("frontier",front)):
                    t=policy[0] if policy else np.inf
                    dev=stats(q[d],exact[d],T[d],C[d],S[d],t)
                    subgroup={}
                    for v in (-5,5):
                        ic=c[ser[c]==v];idev=d[ser[d]==v]
                        ca=stats(q[ic],exact[ic],T[ic],C[ic],S[ic],t);dd=stats(q[idev],exact[idev],T[idev],C[idev],S[idev],t)
                        assert ca["clean_far"]<=far+1e-12
                        subgroup[str(v)]=dict(cal=ca,dev=dd)
                    emit("PRESERVE_RESULT",kind=kind,arm=name,far=far,policy=label,cal=policy[1] if policy else None,dev=dev,subgroups=subgroup,release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);ap.add_argument("--cap",type=int,default=12);a=ap.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    train(collect(a.work,a.cap));emit("PRESERVE_TERMINAL",scope="real learner audio + simulated two-strength echo; native AEC3, fixed waveform blends, dual-path learned verifier, common worst-condition calibration, reused dev; no physical latency or approved policy",release_approved=False)
