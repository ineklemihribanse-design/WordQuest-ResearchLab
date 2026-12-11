"""Five-track research sprint, natural L2 labels only for held evaluation.
L2-ARCTIC CC BY-NC: research only, no weights, waveforms or row-level exports.
Synthetic edits are intended perturbations, not human-verified errors.
"""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from learner_boundary_experts import acquire,parse,SPLIT,acoustic
from ctc_event_hard_negatives import get_model,canonical
from boundary_edit_specialists_v2 import feature,extra_evidence,selftest
from decisionlab_score_audit import choose,stats
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def infer(x,ex,m,st,rf):
    with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
    return lp,(np.arange(len(lp))*st+(rf-1)/2)/16000
def evidence(x,lp,centers,auto,i,kind,tid,blank):
    old=feature(lp,centers,auto,i,kind,tid,blank)
    old=old.get("multiwindow") if old else None
    new=extra_evidence(lp,centers,auto,i,kind,tid,blank) if kind!="sub" else None
    # Physical stream independent of CTC: acoustic features of fixed
    # nominal window, plus local duration and expected phone IDs.
    if kind=="ins":
        focus=(auto[i-1][5]+auto[i][4])/2;lo,hi=focus-.045,focus+.045
        expected=auto[i-1][1];neighbor=auto[i][1]
    else:
        lo,hi=auto[i][4:6];expected=auto[i][1];neighbor=auto[i-1][1] if i else -1
    lo=max(0,lo);hi=min(len(x)/16000,hi)
    physical=None
    if 0<=expected<39 and hi-lo>=.02:
        z=np.r_[acoustic(x,lo,hi),np.eye(39)[expected],np.eye(40)[neighbor+1]].astype("f")
        if np.isfinite(z).all():physical=z
    return old,new,physical
def join(left,right,n=80):
    # Symmetric short crossfade, no inserted marker or silence.
    k=min(n,len(left)//3,len(right)//3)
    if k<=0:return np.r_[left,right]
    w=np.linspace(0,1,k,dtype="f")
    return np.r_[left[:-k],left[-k:]*(1-w)+right[:k]*w,right[k:]]
def edit_wave(x,lo,hi,donor,kind):
    if not 0<=lo<hi<=len(x):return None
    if kind=="del":y=join(x[:lo],x[hi:])
    elif kind=="ins":y=join(join(x[:lo],donor),x[lo:])
    else:y=join(join(x[:lo],donor),x[hi:])
    return y.astype("f") if len(y)>=3200 and np.isfinite(y).all() else None
def synthetic(x,auto,ref,rng,sp,ex,m,tid,blank,st,rf):
    # At most one clean three-phone region per utterance. Donor is a
    # different observed clean phone from the same fit speaker and recording.
    clean=[i for i,r in enumerate(ref) if r[3]=="none" and r[1]>=0 and r[5]-r[4]>=.04]
    eligible=[i for i in clean if i-1 in clean and i+1 in clean and auto[i+1][5]-auto[i-1][4]<=.8]
    if not eligible:return []
    i=int(rng.choice(eligible));donors=[j for j in clean if abs(j-i)>2 and ref[j][1] not in {ref[k][1] for k in (i-1,i,i+1)}]
    if not donors:return []
    j=int(rng.choice(donors));l=max(0,round((auto[i-1][4]-.10)*16000));r=min(len(x),round((auto[i+1][5]+.10)*16000))
    lo,hi=round(ref[i][4]*16000)-l,round(ref[i][5]*16000)-l
    donor=x[round(ref[j][4]*16000):round(ref[j][5]*16000)]
    clip=x[l:r].copy()
    if not 0<=lo<hi<=len(clip) or len(donor)<320:return []
    # Expected spans are automatic reference spans, globally scaled to
    # edited duration; never supply true edited boundaries to event model.
    a=[list(v) for v in auto[i-1:i+2]]
    for v in a:v[4]-=l/16000;v[5]-=l/16000
    out=[]
    for kind in ("sub","del","ins"):
        for truth in (False,True):
            if truth:
                cut=hi if kind=="ins" else lo
                end=min(len(clip),cut+1) if kind=="ins" else hi
                y=edit_wave(clip,cut,end,donor,kind)
            else:
                # Same-phone sham splice with identical crossfade pipeline.
                y=edit_wave(clip,lo,hi,clip[lo:hi],"sub")
            if y is None:continue
            ratio=len(y)/len(clip);nom=[tuple(v[:4]+[v[4]*ratio,v[5]*ratio]) for v in a]
            lp,t=infer(y,ex,m,st,rf);at=2 if kind=="ins" else 1
            z=evidence(y,lp,t,nom,at,kind,tid,blank)
            out.append((kind,(sp,truth,ref[j][1] if truth and kind!="del" else -1,not truth,z)))
    return out
def collect(work,cap,mode):
    ex,m,tid,blank,st,rf=get_model();natural={k:[] for k in ("sub","del","ins")};synth={k:[] for k in natural}
    seen={};audit=collections.Counter();rng=np.random.default_rng(762)
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"))
        pair=canonical(gold,auto)
        if pair is None or not auto:audit["unmatched"]+=1;continue
        ref,gaps=pair;h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("cross speaker duplicate")
            continue
        seen[h]=sp;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
        x=x.astype("f")/32768
        if sr!=16000:
            d=math.gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        lp,t=infer(x,ex,m,st,rf)
        for i,r in enumerate(ref):
            if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
            for k in ("sub","del"):
                truth=r[3]==("substitution" if k=="sub" else "deletion")
                y=r[2] if truth and k=="sub" else -1
                natural[k].append((sp,truth,y,r[3]=="none",evidence(x,lp,t,auto,i,k,tid,blank)))
        for i in range(1,len(ref)):
            gs=gaps[i]
            if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
            natural["ins"].append((sp,bool(gs),gs[0] if gs else -1,not gs,evidence(x,lp,t,auto,i,"ins",tid,blank)))
        if mode=="synthetic" and SPLIT[sp]=="fit":
            for k,row in synthetic(x,auto,ref,rng,sp,ex,m,tid,blank,st,rf):synth[k].append(row)
        audit["used"]+=1
        if (n+1)%48==0:emit("SPRINT_PROGRESS",mode=mode,clips=n+1,natural={k:len(v) for k,v in natural.items()},synthetic={k:len(v) for k,v in synth.items()})
    emit("SPRINT_BANK",mode=mode,audit=dict(audit),natural={k:len(v) for k,v in natural.items()},synthetic={k:len(v) for k,v in synth.items()})
    return natural,synth
def arrays(kind,rows):
    S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool);Y=np.array([r[2] for r in rows]);C=np.array([r[3] for r in rows],bool)
    # Same fixed candidate for both arms; prioritize new when available.
    old=[r[4][0] for r in rows];new=[r[4][1] for r in rows];phy=[r[4][2] for r in rows]
    cand=np.array([b[1] if b is not None else a[1] if a is not None else -2 for a,b in zip(old,new)])
    valid=np.array([a is not None or b is not None for a,b in zip(old,new)])
    X=np.stack([np.r_[a[0] if a is not None else np.zeros(85),b[0] if b is not None else np.zeros(91),v if v is not None else np.zeros(130),a is not None,b is not None,v is not None,np.eye(41)[c+2]] for a,b,v,c in zip(old,new,phy,cand)]).astype("f")
    assert np.isfinite(X).all()
    exact=T&valid&((cand==Y) if kind!="del" else True)
    return S,T,Y,C,cand,valid,X,exact
def model(kind="hgb"):
    return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=20,l2_regularization=5,random_state=762) if kind=="hgb" else make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400))
def fit(m,x,y,w=None):
    if w is None:return m.fit(x,y)
    if hasattr(m,"steps"):return m.fit(x,y,logisticregression__sample_weight=w)
    return m.fit(x,y,sample_weight=w)
def prob(m,x):return m.predict_proba(x)[:,1]
def run(kind,rows,syn,mode):
    S,T,Y,C,A,V,X,E=arrays(kind,rows);part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert all(not set(S[a])&set(S[b]) for a,b in ((f,c),(f,d),(c,d)))
    ft=f[V[f]];ct=c[V[c]];dt=d[V[d]];te=np.r_[ct,dt]
    emit("SPRINT_SUPPORT",mode=mode,kind=kind,events=[int(T[ix].sum()) for ix in (f,c,d)],exact_candidates=[int(E[ix].sum()) for ix in (f,c,d)],coverage=[float(V[ix].mean()) for ix in (f,c,d)])
    if not len(te) or len(np.unique(E[ft]))<2:
        emit("SPRINT_BLOCKED",mode=mode,kind=kind,reason="insufficient exact labels");return
    def evaluate(name,p):
        for far in (.002,.01):
            gate,front=choose(p[c],E[c],T[c],C[c],S[c],goal=.95,far=far)
            emit("SPRINT_RESULT",mode=mode,kind=kind,arm=name,far=far,gate_cal=gate[1] if gate else None,gate_dev=stats(p[d],E[d],T[d],C[d],S[d],gate[0] if gate else np.inf),frontier_cal=front[1] if front else None,frontier_dev=stats(p[d],E[d],T[d],C[d],S[d],front[0]) if front else None,release_approved=False)
    def score(name,m,xx=X,train=ft,w=None):
        fit(m,xx[train],E[train],w);p=np.full(len(T),-np.inf);p[te]=prob(m,xx[te]);evaluate(name,p);return p
    score("matched_natural_hgb",model())
    if mode=="synthetic":
        if not syn:emit("SPRINT_BLOCKED",mode=mode,kind=kind,reason="no synthetic examples");return
        sS,sT,sY,sC,sA,sV,sX,sE=arrays(kind,syn)
        assert set(sS)<=set(S[f]) and not set(sS)&set(S[np.r_[c,d]])
        si=np.flatnonzero(sV);emit("SYNTH_SUPPORT",kind=kind,rows=len(si),intended_errors=int(sT[si].sum()),exact_candidates=int(sE[si].sum()))
        if len(np.unique(sE[si]))<2:emit("SPRINT_BLOCKED",mode=mode,kind=kind,reason="no exact synthetic candidates");return
        for weight in (.25,1.):
            m=model();fit(m,np.r_[X[ft],sX[si]],np.r_[E[ft],sE[si]],np.r_[np.ones(len(ft)),np.full(len(si),weight)])
            p=np.full(len(T),-np.inf);p[te]=prob(m,X[te]);evaluate("synthetic_weight_"+str(weight),p)
        # Actual pretraining on edited audio, then refit a logistic verifier
        # on natural data using pretrained synthetic evidence as an extra feature.
        pre=model("lr");fit(pre,sX[si],sE[si]);aug=np.c_[X,prob(pre,X)]
        score("synthetic_pretrained_evidence",model(),aug)
    elif mode=="hard":
        oof=np.zeros(len(ft));groups=S[ft]
        for tr,va in GroupKFold(n_splits=4).split(X[ft],E[ft],groups):
            if len(np.unique(E[ft[tr]]))<2:continue
            m=model();fit(m,X[ft[tr]],E[ft[tr]]);oof[va]=prob(m,X[ft[va]])
        neg=~E[ft];hard=neg&(oof>=np.quantile(oof[neg],.9))
        emit("HARD_SUPPORT",kind=kind,hard=int(hard.sum()),hard_clean=int((hard&C[ft]).sum()),hard_other=int((hard&~C[ft]).sum()))
        for weight in (3.,7.):
            w=np.where(hard,weight,1.);score("oof_hard_"+str(weight),model(),w=w)
        score("oof_hard_lr",model("lr"),w=np.where(hard,5.,1.))
    elif mode=="fusion":
        # Independent CTC and physical evidence heads, with group-OOF
        # predictions for stack fit, final refit on all fit speakers.
        blocks=[X[:,:85],X[:,85:176],X[:,176:306],X[:,306:]]
        if kind=="sub":blocks.pop(1)
        oof=np.zeros((len(ft),len(blocks)));held=np.zeros((len(te),len(blocks)))
        for j,xx in enumerate(blocks):
            for tr,va in GroupKFold(n_splits=4).split(xx[ft],E[ft],S[ft]):
                if len(np.unique(E[ft[tr]]))<2:continue
                m=model("lr");fit(m,xx[ft[tr]],E[ft[tr]]);oof[va,j]=prob(m,xx[ft[va]])
            m=model("lr");fit(m,xx[ft],E[ft]);held[:,j]=prob(m,xx[te])
            p=np.full(len(T),-np.inf);p[te]=held[:,j];evaluate("evidence_"+str(j),p)
        for name in ("mean","minimum","stack_lr","stack_hgb"):
            if name=="mean":pred=held.mean(1)
            elif name=="minimum":pred=held.min(1)
            else:
                m=model("lr" if name=="stack_lr" else "hgb");fit(m,oof,E[ft]);pred=prob(m,held)
            p=np.full(len(T),-np.inf);p[te]=pred;evaluate(name,p)
    else:
        # No synthetic or new classifier training in natural audit beyond
        # the matched reference; quantify candidate/coverage bottlenecks.
        for ix,label in ((c,"cal"),(d,"dev")):
            err=T[ix];supported=err&V[ix]
            emit("NATURAL_AUDIT",kind=kind,split=label,events=int(err.sum()),covered_errors=int(supported.sum()),exact_candidate=int(E[ix].sum()),missed_candidate=int((supported&~E[ix]).sum()),uncovered=int((err&~V[ix]).sum()),speakers=len(set(S[ix])),source="L2-ARCTIC reused natural evaluation")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=("synthetic","hard","fusion","validation"),required=True);ap.add_argument("--work",type=Path,required=True);ap.add_argument("--cap",type=int,default=36);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    # Check synthetic edit direction on non-person generated tones.
    x=np.sin(np.arange(16000)*.03).astype("f");y=x[1000:3000]
    assert len(edit_wave(x,4000,6000,y,"del"))<len(x)
    assert len(edit_wave(x,4000,4001,y,"ins"))>len(x)
    natural,syn=collect(a.work,a.cap,a.mode)
    for k,r in natural.items():run(k,r,syn[k],a.mode)
    emit("SPRINT_TERMINAL",mode=a.mode,scope="research-only, real held speaker annotations, previously used corpus; synthetic only fit; no independent final holdout",release_approved=False)
