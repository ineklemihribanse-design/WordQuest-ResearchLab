"""Rank all 39 alternatives before deciding. Natural human labels on held speakers.
Pseudo-reference perturbations use unmodified fit audio, not artificial waveforms.
L2-ARCTIC CC BY-NC, private research; no weights, row data, audio exported.
"""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from learner_boundary_experts import acquire,parse,SPLIT,PHONES
from ctc_event_hard_negatives import get_model,canonical,ctc
from boundary_edit_specialists_v2 import ctc_batch,selftest
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def candidates(lp,t,auto,i,kind,tid,blank):
    n=len(auto)
    if kind=="ins":
        if not 0<i<n:return None
        a,b=i-1,i;k=1
        pivot=(auto[a][5]+auto[b][4])/2;fl,fh=pivot-.05,pivot+.05
    else:
        a=max(0,i-1);b=min(n-1,i+1);k=i-a
        fl,fh=auto[i][4:6]
    ids=[r[1] for r in auto[a:b+1]]
    if min(ids)<0 or max(ids)>=39:return None
    seq=tid[ids].tolist();exp=ids[k] if kind!="ins" else ids[0]
    lo,hi=auto[a][4],auto[b][5]
    if not(0<=lo<hi and hi-lo<=2 and fl<fh):return None
    cand=np.array([-1] if kind=="del" else [j for j in range(39) if kind=="ins" or j!=exp])
    if kind=="del":
        alternatives=[seq[:k]+seq[k+1:]]
        rivals=[seq[:k]+[tid[j]]+seq[k+1:] for j in range(39) if j!=exp]
    elif kind=="sub":
        alternatives=[seq[:k]+[tid[j]]+seq[k+1:] for j in cand]
        rivals=[seq[:k]+seq[k+1:]]
    else:
        alternatives=[seq[:k]+[tid[j]]+seq[k:] for j in cand]
        rivals=[seq[:j]+[tid[v]]+seq[j+1:] for j in range(len(seq)) for v in range(39) if tid[v]!=seq[j]]
    vals=[];rival=[];present=[]
    for left,right in ((.015,.015),(.045,.015),(.015,.045),(.045,.045),(.075,.075)):
        ix=np.flatnonzero((t>=max(0,lo-left))&(t<=hi+right))
        if len(ix)<3:vals.append(np.full(len(cand),-60.));rival.append(-60.);present.append(0.);continue
        z=lp[ix];base=ctc(z,seq,blank)
        if not np.isfinite(base):vals.append(np.full(len(cand),-60.));rival.append(-60.);present.append(0.);continue
        v=ctc_batch(z,alternatives,blank);rv=ctc_batch(z,rivals,blank)
        vals.append(np.clip((v-base)/len(ix),-60,60))
        rival.append(float(np.clip((rv.max()-base)/len(ix),-60,60)))
        present.append(float(np.isfinite(v).any()))
    if not any(present):return None
    mat=np.stack(vals,1);good=np.asarray(present,dtype=bool);m=mat[:,good]
    avg=m.mean(1);order=np.argsort(-avg);rank=np.empty(len(cand));rank[order]=np.arange(len(cand))
    focus=np.flatnonzero((t>=max(0,fl-.02))&(t<=fh+.02))
    if not len(focus):return None
    pp=np.exp(lp[focus]);cl=np.array([blank if j<0 else tid[j] for j in cand])
    q=pp[:,cl];p=pp[:,tid[exp]]
    rv=np.mean(np.asarray(rival)[good])
    base=np.c_[mat,np.tile(present,(len(cand),1)),avg,m.max(1),m.min(1),m.std(1),avg-avg.max(),rank/39,avg-rv,
        q.mean(0),q.max(0),q.std(0),np.mean(q>p[:,None],axis=0),
        np.full(len(cand),p.mean()),np.full(len(cand),p.max()),np.full(len(cand),pp[:,blank].mean()),
        np.full(len(cand),np.log(max(fh-fl,.005))),np.full(len(cand),len(focus)),
        np.tile(np.eye(39)[exp],(len(cand),1)),np.eye(40)[cand+1]]
    assert np.isfinite(base).all()
    return (cand,base.astype("f"),avg.astype("f"))
def pseudo(auto,ref,gaps,kind,rng):
    # All audio unchanged. Deliberately corrupt only the expected sequence.
    # Clean fit spans and surrounding context must be expert-confirmed.
    good=[i for i,r in enumerate(ref) if 0<i<len(ref)-1 and all(ref[j][3]=="none" and ref[j][1]>=0 for j in (i-1,i,i+1)) and not gaps[i] and not gaps[i+1] and auto[i][5]-auto[i][4]>=.04]
    if not good:return None
    i=int(rng.choice(good));a=[list(r) for r in auto]
    observed=ref[i][1];alts=[j for j in range(39) if j!=observed and j!=ref[i-1][1] and j!=ref[i+1][1]]
    alt=int(rng.choice(alts))
    if kind=="sub":a[i][1]=alt;truth=observed;at=i
    elif kind=="ins":del a[i];truth=observed;at=i
    else:
        # Split one expected span into two; audio lacks the inserted target.
        # Both positions get plausible non-zero nominal durations.
        r=a[i].copy();mid=(r[4]+r[5])/2
        a[i][5]=mid;r[4]=mid;r[1]=alt;a.insert(i+1,r)
        truth=-1;at=i+1
    return [tuple(r) for r in a],at,truth
def collect(work,cap,kind):
    ex,m,tid,blank,st,rf=get_model();rows=[];syn=[];seen={};audit=collections.Counter();rng=np.random.default_rng(762)
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"))
        match=canonical(gold,auto)
        if match is None or not auto:audit["unmatched"]+=1;continue
        ref,gaps=match;h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[h]=sp;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
        x=x.astype("f")/32768
        if sr!=16000:
            d=math.gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
        t=(np.arange(len(lp))*st+(rf-1)/2)/16000
        for i in (range(1,len(ref)) if kind=="ins" else range(len(ref))):
            if kind=="ins":
                gs=gaps[i]
                if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                truth=bool(gs);y=gs[0] if gs else -1;clean=not gs
            else:
                r=ref[i]
                if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
                truth=r[3]==("deletion" if kind=="del" else "substitution")
                y=r[2] if truth and kind=="sub" else -1;clean=r[3]=="none"
            z=candidates(lp,t,auto,i,kind,tid,blank)
            rows.append((sp,truth,y,clean,z))
        if SPLIT[sp]=="fit":
            # Same unchanged fit audio, prompt perturbation only, no synthetic
            # calibration or test. Multiple random edits on separate references.
            for _ in range(3):
                p=pseudo(auto,ref,gaps,kind,rng)
                if p is None:continue
                b,i,y=p;z=candidates(lp,t,b,i,kind,tid,blank)
                if z is not None:syn.append((sp,True,y,False,z))
        audit["used"]+=1
        if (n+1)%48==0:emit("RANK_PROGRESS",kind=kind,clips=n+1,rows=len(rows),pseudo=len(syn))
    emit("RANK_BANK",kind=kind,rows=len(rows),pseudo=len(syn),audit=dict(audit))
    return rows,syn
def fit_bank(rows,kind,seed,synthetic=False):
    rng=np.random.default_rng(seed);X=[];Y=[];W=[];counts=collections.Counter()
    for sp,event,truth,clean,z in rows:
        if z is None:continue
        cand,x,raw=z;positive=(cand==truth)&event
        # Include every positive and top eight rivals. Sample four from the
        # remaining easy negatives; no labels from calibration/development.
        top=np.argsort(-raw)[:8]
        other=np.setdiff1d(np.arange(len(cand)),top)
        keep=np.unique(np.r_[np.flatnonzero(positive),top,rng.choice(other,min(4,len(other)),replace=False)])
        X.append(x[keep]);Y.append(positive[keep])
        w=np.where(positive[keep],4.,1.)* (.35 if synthetic else 1.)
        W.append(w);counts["pos"]+=int(positive[keep].sum());counts["neg"]+=int((~positive[keep]).sum())
    assert X
    return np.concatenate(X),np.concatenate(Y),np.concatenate(W),dict(counts)
def predict(rows,model=None):
    # Candidate scoring batched by slots, retain abstentions as missed events.
    out=[]
    for j in range(0,len(rows),256):
        batch=rows[j:j+256];valid=[r[4] for r in batch if r[4] is not None]
        if valid and model is not None:
            scores=model.predict_proba(np.concatenate([v[1] for v in valid]))[:,1]
        else:scores=None
        pos=0
        for r in batch:
            z=r[4]
            if z is None:out.append(None);continue
            cand,x,raw=z
            q=raw if model is None else scores[pos:pos+len(cand)]
            pos+=len(cand);ix=np.argsort(-q,kind="stable");out.append((cand[ix],q[ix]))
    return out
def evaluate(kind,arm,rows,scores):
    S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool);Y=np.array([r[2] for r in rows]);C=np.array([r[3] for r in rows],bool)
    part=np.array([SPLIT[s] for s in S]);c,d=[np.flatnonzero(part==k) for k in ("cal","dev")]
    Q=np.array([v[1][0] if v else -np.inf for v in scores])
    E=T&np.array([v is not None and v[0][0]==y for v,y in zip(scores,Y)])
    for label,ix in (("cal",c),("dev",d)):
        ceiling={str(k):int(sum(T[i] and scores[i] is not None and Y[i] in scores[i][0][:k] for i in ix))/max(1,int(T[ix].sum())) for k in (1,3,5,10,39)}
        emit("RANK_CEILING",kind=kind,arm=arm,split=label,events=int(T[ix].sum()),top=ceiling,covered=int(np.isfinite(Q[ix]).sum()))
    for far in (.002,.01):
        gate,front=choose(Q[c],E[c],T[c],C[c],S[c],goal=.95,far=far)
        emit("RANK_RESULT",kind=kind,arm=arm,far=far,gate_cal=gate[1] if gate else None,gate_dev=stats(Q[d],E[d],T[d],C[d],S[d],gate[0] if gate else np.inf),frontier_cal=front[1] if front else None,frontier_dev=stats(Q[d],E[d],T[d],C[d],S[d],front[0]) if front else None,release_approved=False)
def train(kind,rows,syn):
    f=[r for r in rows if SPLIT[r[0]]=="fit"];held=[r for r in rows if SPLIT[r[0]]!="fit"]
    assert not {r[0] for r in f}&{r[0] for r in held}
    assert {r[0] for r in syn}<={r[0] for r in f}
    X,Y,W,n=fit_bank(f,kind,762);emit("RANK_FIT",kind=kind,natural=n,pseudo_slots=len(syn))
    assert len(np.unique(Y))==2
    evaluate(kind,"raw_all_candidates",held,predict(held))
    for name,model in (("lr",make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=300))),("hgb",HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=24,l2_regularization=5,random_state=762))):
        if name=="lr":model.fit(X,Y,logisticregression__sample_weight=W)
        else:model.fit(X,Y,sample_weight=W)
        evaluate(kind,"natural_"+name,held,predict(held,model))
    if syn:
        sx,sy,sw,sn=fit_bank(syn,kind,763,True);emit("RANK_PSEUDO",kind=kind,support=sn)
        if sy.any():
            model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=24,l2_regularization=5,random_state=762)
            model.fit(np.concatenate([X,sx]),np.r_[Y,sy],sample_weight=np.r_[W,sw])
            evaluate(kind,"natural_plus_prompt_perturbation",held,predict(held,model))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--kind",choices=("sub","del","ins"),required=True);ap.add_argument("--cap",type=int,default=60);ap.add_argument("--work",type=Path,required=True);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    # Exact candidate dimensions and ranking finite checks on simulated log probabilities.
    t=np.arange(30)*.02;lp=np.log(np.full((30,40),1/40));auto=[("X",j,j,"none",.1+j*.12,.22+j*.12) for j in range(3)]
    for k in ("sub","del","ins"):
        z=candidates(lp,t,auto,1,k,np.arange(1,40),0)
        assert z is not None and len(z[0])=={"sub":38,"del":1,"ins":39}[k]
    r,s=collect(a.work,a.cap,a.kind);assert r;train(a.kind,r,s)
    emit("RANK_TERMINAL",kind=a.kind,scope="all-candidate ranking; natural held L2 annotations; development speakers reused; only aggregate output; no product acceptance",release_approved=False)
