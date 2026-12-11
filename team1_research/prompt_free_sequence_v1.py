"""Prompt-free acoustic sequence decoding and edit detection. Full pinned
L2-ARCTIC natural annotations, research-only CC BY-NC. No exported weights."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from learner_boundary_experts import parse,SPLIT,PHONES
from full_natural_intake_v1 import acquire
from ctc_event_hard_negatives import get_model,canonical
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def decode(p,tid,blank):
    inv={int(v):i for i,v in enumerate(tid)}
    path=p.argmax(1);out=[];i=0
    while i<len(path):
        j=i+1
        while j<len(path) and path[j]==path[i]:j+=1
        v=int(path[i])
        if v!=blank:
            out.append((inv.get(v,-1),i,j,float(p[i:j,v].mean())))
        i=j
    return out
def align(ref,obs,gap_cost=1.):
    # Reference is used only after acoustic decoding. No forced prompt
    # path, gold timestamps or labels enter the decoding.
    n,m=len(ref),len(obs);D=np.zeros((n+1,m+1));B=np.zeros((n+1,m+1),np.int8)
    D[:,0]=np.arange(n+1)*gap_cost;D[0,:]=np.arange(m+1)*gap_cost
    B[1:,0]=1;B[0,1:]=2
    for i in range(1,n+1):
        for j in range(1,m+1):
            a=ref[i-1];b=obs[j-1][0]
            v=(D[i-1,j-1]+float(a!=b),D[i-1,j]+gap_cost,D[i,j-1]+gap_cost)
            k=int(np.argmin(v));D[i,j]=v[k];B[i,j]=k
    slots=[None]*n;gaps=[[] for _ in range(n+1)];i,j=n,m
    while i or j:
        k=B[i,j]
        if k==0:slots[i-1]=obs[j-1];i-=1;j-=1
        elif k==1:i-=1
        else:gaps[i].append(obs[j-1]);j-=1
    for g in gaps:g.reverse()
    return slots,gaps
def bank(work,cap):
    ex,m,tid,blank,st,rf=get_model();rows={k:[] for k in ("sub","del","ins")};audit=collections.Counter();seen={}
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"));match=canonical(gold,auto)
        if match is None or not auto or any(v[1]<0 for v in auto):audit["unmatched_or_unknown_reference"]+=1;continue
        ref,gg=match;h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[h]=sp;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
        x=x.astype("f")/32768
        if sr!=16000:
            d=math.gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():audit["audio_excluded"]+=1;continue
        with torch.inference_mode():p=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].softmax(-1).numpy()
        t=(np.arange(len(p))*st+(rf-1)/2)/16000
        obs=decode(p,tid,blank)
        # Unknown channels retain an unknown symbol, never silently relabel.
        ss,gs=align([v[1] for v in auto],obs)
        ss2,gs2=align([v[1] for v in auto],obs,.65)
        for kind in rows:
            for i in (range(1,len(ref)) if kind=="ins" else range(len(ref))):
                if kind=="ins":
                    z=gg[i]
                    if len(z)>1 or (z and z[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                    event=bool(z);truth=z[0] if z else -1;clean=not z
                    q=gs[i];q2=gs2[i];expected=auto[i-1][1];pivot=(auto[i-1][5]+auto[i][4])/2;lo,hi=pivot-.06,pivot+.06
                    cand=q[0][0] if len(q)==1 else -1
                    alt2=q2[0][0] if len(q2)==1 else -1
                    strength=q[0][3] if len(q)==1 else 0.
                    proposed=cand>=0
                    count=len(q)
                else:
                    r=ref[i]
                    if r[3] not in ("none","substitution","deletion"):continue
                    event=r[3]==("substitution" if kind=="sub" else "deletion")
                    truth=r[2] if event and kind=="sub" else -1;clean=r[3]=="none";expected=auto[i][1];lo,hi=auto[i][4:6]
                    v=ss[i];v2=ss2[i];cand=v[0] if v else -1;alt2=v2[0] if v2 else -1
                    strength=v[3] if v else 0.;count=int(v is not None)
                    proposed=(cand>=0 and cand!=expected) if kind=="sub" else v is None
                    if kind=="del":cand=-1
                ix=np.flatnonzero((t>=max(0,lo-.02))&(t<=hi+.02))
                if len(ix):
                    a=p[ix];b=a[:,tid];z=np.r_[b.mean(0),b.max(0),a[:,blank].mean(),np.log(max(hi-lo,.005)),np.eye(39)[expected],np.eye(40)[cand+1],np.eye(40)[alt2+1],strength,count,float(proposed),float(cand==alt2),len(obs)/max(1,len(auto))]
                    z=z.astype("f")
                else:z=None
                exact=event and proposed and cand==truth
                raw=(1-strength if kind=="del" else strength) if proposed and z is not None else -np.inf
                rows[kind].append((sp,event,exact,clean,raw,z,proposed))
        audit["used"]+=1
        if (n+1)%100==0:emit("SEQ_PROGRESS",clips=n+1,used=audit["used"])
    emit("SEQ_BANK",audit=dict(audit),slots={k:len(v) for k,v in rows.items()})
    return rows
def train(rows):
    for kind,r in rows.items():
        S=np.array([x[0] for x in r]);T=np.array([x[1] for x in r],bool);E=np.array([x[2] for x in r],bool);C=np.array([x[3] for x in r],bool);raw=np.array([x[4] for x in r]);V=np.array([x[5] is not None and x[6] for x in r]);part=np.array([SPLIT[s] for s in S])
        f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")];fit=f[V[f]];held=np.flatnonzero(V)
        assert not set(S[f])&set(S[d]);assert len(np.unique(E[fit]))==2
        model=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=24,l2_regularization=5,random_state=762).fit(np.stack([r[i][5] for i in fit]),E[fit])
        learned=np.full(len(r),-np.inf);learned[held]=model.predict_proba(np.stack([r[i][5] for i in held]))[:,1]
        emit("SEQ_SUPPORT",kind=kind,events=[int(T[i].sum()) for i in (f,c,d)],candidate_ceiling=[float(E[i].sum()/max(1,T[i].sum())) for i in (f,c,d)])
        for arm,q in (("greedy_edit",raw),("learned_edit_verifier",learned)):
            for far in (.002,.01,.05):
                gate,front=choose(q[c],E[c],T[c],C[c],S[c],goal=.95,far=far)
                emit("SEQ_RESULT",kind=kind,arm=arm,far=far,gate_cal=gate[1] if gate else None,gate_dev=stats(q[d],E[d],T[d],C[d],S[d],gate[0] if gate else np.inf),frontier_cal=front[1] if front else None,frontier_dev=stats(q[d],E[d],T[d],C[d],S[d],front[0]) if front else None,release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cap",type=int,default=0);ap.add_argument("--work",type=Path,required=True);a=ap.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    o=[(1,0,1,.9),(4,2,3,.8),(2,4,5,.9)];s,g=align([1,2],o);assert s[0][0]==1 and s[1][0]==2 and g[1][0][0]==4
    s,g=align([1,2,3],[(1,0,1,.9),(3,2,3,.9)]);assert s[1] is None
    train(bank(a.work,a.cap));emit("SEQ_TERMINAL",scope="full eligible pinned mirror; greedy prompt-free decode followed by edit alignment; reused speaker dev; research only",release_approved=False)
