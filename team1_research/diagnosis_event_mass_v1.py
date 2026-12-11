"""Local CTC event-mass versus max-rival evidence, fixed frozen model.
Natural L2-ARCTIC research only, no retraining or weights exported.
Separate substitution/deletion/insertion; oracle identity only for analysis."""
import argparse,collections,json,math
from pathlib import Path
import numpy as np,torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp
from learner_boundary_experts import acquire,parse,SPLIT
from ctc_event_hard_negatives import get_model,canonical,ctc
from boundary_edit_specialists_v2 import ctc_batch,selftest
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def evidence(lp,t,auto,i,kind,tid,blank):
    n=len(auto)
    if kind=="ins":
        if not 0<i<n:return None
        a,b,k=i-1,i,1
    else:
        a,b=max(0,i-1),min(n-1,i+1);k=i-a
    e=[r[1] for r in auto[a:b+1]]
    if min(e)<0:return None
    seq=tid[e].tolist();lo,hi=auto[a][4],auto[b][5]
    if not 0<=lo<hi or hi-lo>2:return None
    ix=np.flatnonzero((t>=max(0,lo-.045))&(t<=hi+.045))
    if len(ix)<3:return None
    z=lp[ix];base=ctc(z,seq,blank)
    if not np.isfinite(base):return None
    if kind=="del":ids=[-1];hyp=[seq[:k]+seq[k+1:]]
    elif kind=="sub":
        ids=[j for j in range(39) if j!=e[k]];hyp=[seq[:k]+[int(tid[j])]+seq[k+1:] for j in ids]
    else:
        ids=list(range(39));hyp=[seq[:k]+[int(tid[j])]+seq[k:] for j in ids]
    v=ctc_batch(z,hyp,blank)
    if not np.isfinite(v).any():return None
    # All hypotheses are distinct collapsed sequences within a local window.
    # Uniform log-mean arm compensates for different hypothesis counts.
    j=int(np.argmax(v));mx=float((v[j]-base)/len(ix));mass=float((logsumexp(v)-base)/len(ix))
    mean=float(mass-np.log(len(ids))/len(ix))
    return ids[j],mx,mass,mean
def run(work,cap):
    ex,m,tid,blank,stride,rf=get_model();rows={k:[] for k in ("sub","del","ins")};audit=collections.Counter()
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"));c=canonical(gold,auto)
        if c is None or not auto:audit["unmatched"]+=1;continue
        ref,gaps=c;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
        x=x.astype("f")/32768
        if sr!=16000:
            k=math.gcd(sr,16000);x=resample_poly(x,16000//k,sr//k).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
        t=(np.arange(len(lp))*stride+(rf-1)/2)/16000
        for kind in rows:
            for i in (range(1,len(ref)) if kind=="ins" else range(len(ref))):
                if kind=="ins":
                    gs=gaps[i]
                    if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                    event=bool(gs);truth=gs[0] if gs else -1;clean=not gs and all(ref[j][3]=="none" for j in (i-1,i))
                else:
                    r=ref[i]
                    if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
                    event=r[3]==("substitution" if kind=="sub" else "deletion");truth=r[2] if event and kind=="sub" else -1;clean=r[3]=="none"
                z=evidence(lp,t,auto,i,kind,tid,blank)
                rows[kind].append((sp,event,truth,clean,z))
        audit["used"]+=1
        if (n+1)%48==0:emit("EVENT_MASS_PROGRESS",clips=n+1,used=audit["used"])
    for kind,rs in rows.items():
        S=np.array([r[0] for r in rs]);T=np.array([r[1] for r in rs],bool);Y=np.array([r[2] for r in rs]);C=np.array([r[3] for r in rs],bool);part=np.array([SPLIT[s] for s in S])
        c,d=[np.flatnonzero(part==k) for k in ("cal","dev")]
        pred=np.array([r[4][0] if r[4] is not None else -999 for r in rs])
        for j,arm in ((1,"max"),(2,"mass"),(3,"uniform_logmean")):
            Q=np.array([r[4][j] if r[4] is not None else -np.inf for r in rs])
            for task,E in (("detect",T),("exact",T&(pred==Y))):
                gate,front=choose(Q[c],E[c],T[c],C[c],S[c])
                emit("EVENT_MASS_RESULT",kind=kind,arm=arm,task=task,dev_events=int(T[d].sum()),coverage=int(np.isfinite(Q[d]).sum()),cal_strict=gate,dev_strict=stats(Q[d],E[d],T[d],C[d],S[d],gate[0]) if gate else None,cal_frontier=front,dev_frontier=stats(Q[d],E[d],T[d],C[d],S[d],front[0]) if front else None,release_eligible=False)
    emit("EVENT_MASS_TERMINAL",audit=dict(audit),scope="same local CTC frozen model, repeated development subset, all three event types; no independent diagnosis acceptance",release_eligible=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--per-speaker",type=int,default=20);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);selftest();run(a.work,a.per_speaker)
