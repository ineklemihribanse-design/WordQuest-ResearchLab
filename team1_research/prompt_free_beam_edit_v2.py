"""Prompt-free CTC prefix beam and all-optimal-path edit posterior.
Full natural L2-ARCTIC annotated subset, CC BY-NC research only.
No prompt used during decoding. Retained beam weights are approximate.
Gold events only for fit/evaluation; no audio/weights/rows exported.
"""
import argparse,collections,math,json,hashlib,itertools
from pathlib import Path
import numpy as np,torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from learner_boundary_experts import parse,SPLIT
from full_natural_intake_v1 import acquire
from ctc_event_hard_negatives import get_model,canonical
from prompt_free_sequence_v1 import decode,align
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def beam(lp,blank,width=8,frame_top=6):
    B={(): (0.,-np.inf)}
    for row in lp:
        top=set(np.argsort(-row)[:frame_top].tolist());top.add(blank)
        N={}
        def add(s,b,v):
            x=list(N.get(s,(-np.inf,-np.inf)));x[b]=np.logaddexp(x[b],v);N[s]=tuple(x)
        for s,(pb,pn) in B.items():
            both=np.logaddexp(pb,pn);add(s,0,both+row[blank])
            for j in top:
                if j==blank:continue
                if s and s[-1]==j:
                    add(s,1,pn+row[j]);add(s+(j,),1,pb+row[j])
                else:add(s+(j,),1,both+row[j])
        B=dict(sorted(N.items(),key=lambda z:float(np.logaddexp(*z[1])),reverse=True)[:width])
    return [(s,float(np.logaddexp(*p))) for s,p in B.items()]
def edit_mass(a,b):
    # Uniform distribution over minimum edit-cost paths for this acoustic hypothesis.
    # Return expected edge counts; repeated insertion presence is capped downstream.
    n,m=len(a),len(b)
    D=np.zeros((n+1,m+1),np.int32);F=np.full((n+1,m+1),-np.inf);F[0,0]=0
    D[:,0]=np.arange(n+1);D[0,:]=np.arange(m+1);F[:,0]=0;F[0,:]=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            costs=(int(D[i-1,j-1])+int(a[i-1]!=b[j-1]),int(D[i-1,j])+1,int(D[i,j-1])+1)
            k=min(costs);D[i,j]=k
            v=[x for c,x in zip(costs,(F[i-1,j-1],F[i-1,j],F[i,j-1])) if c==k]
            F[i,j]=v[0] if len(v)==1 else logsumexp(v)
    R=np.full_like(F,-np.inf);R[n,m]=0;mass=collections.defaultdict(float)
    for i in range(n,-1,-1):
        for j in range(m,-1,-1):
            if i==n and j==m:continue
            edges=[]
            if i<n and j<m:
                k=int(a[i]!=b[j]);edges.append((i+1,j+1,k,("sub",i,b[j]) if k else None))
            if i<n:edges.append((i+1,j,1,("del",i,-1)))
            if j<m:edges.append((i,j+1,1,("ins",i,b[j])))
            vals=[]
            for x,y,c,key in edges:
                if D[i,j]+c!=D[x,y] or not np.isfinite(R[x,y]):continue
                vals.append(R[x,y])
                if key is not None:mass[key]+=float(np.exp(F[i,j]+R[x,y]-F[n,m]))
            if vals:R[i,j]=vals[0] if len(vals)==1 else logsumexp(vals)
    return {k:min(1.,v) for k,v in mass.items()}
def selftest():
    lp=np.log(np.array([[.3,.5,.2],[.4,.2,.4],[.1,.7,.2]]))
    b=dict(beam(lp,0,64,3));p=collections.defaultdict(float)
    for s in itertools.product(range(3),repeat=3):
        k=tuple(v for i,v in enumerate(s) if v!=0 and (i==0 or s[i-1]!=v))
        p[k]+=float(np.exp(sum(lp[i,j] for i,j in enumerate(s))))
    assert all(abs(np.exp(b[k])-v)<1e-8 for k,v in p.items())
    z=edit_mass([1,1],[1]);assert abs(z[("del",0,-1)]-.5)<1e-8 and abs(z[("del",1,-1)]-.5)<1e-8
    assert edit_mass([1,2],[1,3])=={("sub",1,3):1.}
    assert edit_mass([1,2],[1,3,2])=={("ins",1,3):1.}
    emit("BEAM_SELFTEST",passed=True)
def run(work,cap):
    ex,m,tid,blank,_,_=get_model();inv={int(v):i for i,v in enumerate(tid)}
    rows={k:[] for k in ("sub","del","ins")};audit=collections.Counter();seen={}
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"));match=canonical(gold,auto)
        if match is None or not auto or any(r[1]<0 for r in auto):audit["unmatched"]+=1;continue
        ref,gaps=match;expected=[r[1] for r in auto]
        h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            assert seen[h]==sp;audit["duplicate"]+=1;continue
        seen[h]=sp;sr,x=wavfile.read(w);mass=collections.defaultdict(float);greedy={};beam_count=0
        if x.ndim==1 and x.dtype==np.int16 and sr>0:
            x=x.astype("f")/32768
            if sr!=16000:
                k=math.gcd(sr,16000);x=resample_poly(x,16000//k,sr//k).astype("f")
            if .5<=len(x)/16000<=15 and np.isfinite(x).all():
                with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].float().log_softmax(-1).numpy()
                obs=decode(np.exp(lp),tid,blank);ss,gs=align(expected,obs)
                for i,v in enumerate(ss):
                    if v is None:greedy[("del",i)]=(-1,1.)
                    elif v[0]>=0 and v[0]!=expected[i]:greedy[("sub",i)]=(v[0],float(v[3]))
                for i,z in enumerate(gs):
                    if len(z)==1 and z[0][0]>=0:greedy[("ins",i)]=(z[0][0],float(z[0][3]))
                B=beam(lp,blank);logs=np.array([s for _,s in B]);ok=np.isfinite(logs)
                if ok.any():
                    weights=np.exp(logs[ok]-logsumexp(logs[ok]));beam_count=int(ok.sum())
                    for (seq,_),p in zip([z for z,k in zip(B,ok) if k],weights):
                        observed=[inv.get(v,39+v) for v in seq]
                        for key,v in edit_mass(expected,observed).items():mass[key]+=float(p*v)
        if not beam_count:audit["audio_or_decode_missing"]+=1
        for kind in rows:
            for i in (range(1,len(ref)) if kind=="ins" else range(len(ref))):
                if kind=="ins":
                    z=gaps[i]
                    if len(z)>1 or (z and z[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):audit["ins_unknown_or_multi"]+=1;continue
                    event=bool(z);truth=z[0] if z else -1;clean=not z and all(ref[j][3]=="none" for j in (i-1,i));e=expected[i-1]
                else:
                    r=ref[i]
                    if r[3] not in ("none","substitution","deletion"):audit[kind+"_unknown"]+=1;continue
                    event=r[3]==("substitution" if kind=="sub" else "deletion");truth=r[2] if event and kind=="sub" else -1;clean=r[3]=="none";e=expected[i]
                alt,raw=greedy.get((kind,i),(-999,-np.inf))
                cand=[-1] if kind=="del" else list(range(39))
                q=np.array([mass.get((kind,i,j),0.) for j in cand]);j=int(np.argmax(q));pred=cand[j] if q[j]>0 else -999
                score=float(q[j]) if q[j]>0 else -np.inf;order=np.sort(q)
                feature=np.r_[q.max(),min(1.,q.sum()),q[j]-(order[-2] if len(q)>1 else 0.),beam_count/8.,np.eye(39)[e],np.eye(40)[pred+1] if pred>=-1 else np.zeros(40)].astype("f")
                rows[kind].append((sp,event,truth,clean,alt,raw,pred,score,feature if pred>=-1 else None))
        audit["used"]+=1
        if (n+1)%100==0:emit("BEAM_PROGRESS",clips=n+1,used=audit["used"])
    emit("BEAM_DATA",audit=dict(audit),slots={k:len(v) for k,v in rows.items()})
    for kind,rs in rows.items():
        S=np.array([r[0] for r in rs]);T=np.array([r[1] for r in rs],bool);Y=np.array([r[2] for r in rs]);C=np.array([r[3] for r in rs],bool);part=np.array([SPLIT[s] for s in S])
        f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")];assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
        A=np.array([r[4] for r in rs]);G=np.array([r[5] for r in rs]);P=np.array([r[6] for r in rs]);Q=np.array([r[7] for r in rs]);V=np.array([r[8] is not None for r in rs]);ff=f[V[f]];ix=np.flatnonzero(V)
        exact=T&(P==Y)&V
        arms=[("greedy",G,T&(A==Y)&np.isfinite(G)),("beam_path_mass",Q,exact)]
        if len(ff)>100 and exact[ff].sum()>=10 and (~exact[ff]).sum()>=20:
            clf=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,l2_regularization=8,random_state=762)
            clf.fit(np.stack([rs[i][8] for i in ff]),exact[ff],sample_weight=np.where(exact[ff],4.,1.))
            Z=np.full(len(rs),-np.inf);Z[ix]=clf.predict_proba(np.stack([rs[i][8] for i in ix]))[:,1];arms.append(("fit_only_beam_verifier",Z,exact))
        emit("BEAM_CEILING",kind=kind,dev_events=int(T[d].sum()),greedy_exact=int(arms[0][2][d].sum()),beam_exact=int(exact[d].sum()))
        for name,q,e in arms:
            gate,front=choose(q[c],e[c],T[c],C[c],S[c])
            emit("BEAM_RESULT",kind=kind,arm=name,dev_events=int(T[d].sum()),cal_gate=gate,dev_gate=stats(q[d],e[d],T[d],C[d],S[d],gate[0]) if gate else None,cal_frontier=front,dev_frontier=stats(q[d],e[d],T[d],C[d],S[d],front[0]) if front else None,release_eligible=False)
    emit("BEAM_TERMINAL",scope="full matched L2-ARCTIC reused speakers; prompt-free approximate 8-beam decoding then all-optimal edit path marginal; exact natural SUB/DEL/INS; noncommercial no release",release_eligible=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=0);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);selftest();run(a.work,a.cap)
