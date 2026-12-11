"""Controlled diagnosis bottleneck experiment (research only).
Same frozen acoustic model and same utterances; swap only automatic vs
human boundaries, then compare candidate availability and exact error risk.
Gold boundary arm is an oracle, NOT deployable or training input at runtime.
L2-ARCTIC is noncommercial research; no audio or weights exported."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from learner_boundary_experts import acquire,parse,PHONES,SPLIT
from ctc_event_hard_negatives import canonical,get_model
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def collect(work,n):
    ex,m,ids,blank,stride,rf=get_model()
    rows=[];audit=collections.Counter()
    for g,a,w,sp in acquire(work,n):
        gold=parse(g.read_text(encoding="utf-8-sig"));auto=parse(a.read_text(encoding="utf-8-sig"))
        c=canonical(gold,auto)
        if c is None or not auto:audit["unmatched"]+=1;continue
        ref,_=c;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:audit["invalid_audio"]+=1;continue
        x=x.astype("f")/32768
        if sr!=16000:
            k=math.gcd(sr,16000);x=resample_poly(x,16000//k,sr//k).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():audit["invalid_audio"]+=1;continue
        with torch.inference_mode():p=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].softmax(-1).numpy()[:,ids]
        t=(np.arange(len(p))*stride+(rf-1)/2)/16000
        def pool(lo,hi):
            if not 0<=lo<hi<=len(x)/16000+.02 or hi-lo>1.5:return None
            ix=np.flatnonzero((t>=lo)&(t<hi))
            if not len(ix):return None
            return p[ix].mean(0)
        for i,r in enumerate(ref):
            if r[3] not in ("none","substitution") or min(r[1],r[2])<0:continue
            ap=pool(*auto[i][4:6]);gp=pool(*r[4:6])
            rows.append((sp,r[1],r[2],ap,gp))
        audit["used"]+=1
    emit("BOUNDARY_DATA",audit=dict(audit),records=len(rows),speakers=len(set(r[0] for r in rows)))
    return rows
def run(rows):
    S=np.array([r[0] for r in rows]);E=np.array([r[1] for r in rows]);Y=np.array([r[2] for r in rows]);part=np.array([SPLIT[s] for s in S])
    event=E!=Y;clean=~event
    c,d=[np.flatnonzero(part==k) for k in ("cal","dev")]
    assert event[c].sum()>=20 and event[d].sum()>=20 and not(set(S[c])&set(S[d]))
    # No learned threshold from dev. Same eligible denominator for both arms.
    for col,arm in ((3,"automatic"),(4,"human_boundary_oracle")):
        score=np.full(len(rows),-np.inf);alt=np.full(len(rows),-1);rank=np.full(len(rows),40)
        for i,r in enumerate(rows):
            p=r[col]
            if p is None:continue
            order=np.argsort(-p,kind="stable")
            rank[i]=int(np.flatnonzero(order==Y[i])[0])+1
            a=next(j for j in order if j!=E[i]);alt[i]=a
            score[i]=float(np.log(max(p[a],1e-12))-np.log(max(p[E[i]],1e-12)))
        exact=event&(alt==Y)
        gate,front=choose(score[c],exact[c],event[c],clean[c],S[c])
        frontier=stats(score[d],exact[d],event[d],clean[d],S[d],front[0]) if front else None
        emit("BOUNDARY_CAUSAL",arm=arm,dev_slots=len(d),dev_substitutions=int(event[d].sum()),coverage=int(np.isfinite(score[d]).sum()),candidate_topk={str(k):float(((rank[d]<=k)&event[d]).sum()/event[d].sum()) for k in (1,3,5)},best_alternative_ceiling=float(exact[d].sum()/event[d].sum()),calibration_strict=gate,development_strict=stats(score[d],exact[d],event[d],clean[d],S[d],gate[0]) if gate else None,calibration_frontier=front,development_frontier=frontier,release_eligible=False)
    emit("BOUNDARY_TERMINAL",scope="same frozen model paired automatic vs expert boundary on research corpus; reused development speakers, substitution only; oracle cannot be deployed; no insertion/deletion or independent acceptance",release_eligible=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--per-speaker",type=int,default=20);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(collect(a.work,a.per_speaker))
