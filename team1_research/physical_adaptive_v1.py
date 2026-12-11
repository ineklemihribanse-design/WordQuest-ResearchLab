"""Parallel physical contrast and enrollment adaptation trials.
Full previously matched L2 cohort; held queries automatic boundaries only.
No exported data or model weights. Enrollment labels oracle, not deployment.
"""
import argparse,collections,hashlib,json,tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import parselmouth
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score,average_precision_score
from full_l2_target_experts import tree,sha_file,collect
from learner_boundary_experts import PHONES,IDX,SPLIT,parse
from verifier_thresholds import select_threshold
from identity13 import measure
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def split(S):
    p=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(p==k) for k in ("fit","cal","dev")]
    assert [len(set(S[i])) for i in (f,c,d)]==[12,6,6]
    return f,c,d
def model(kind):
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.2,max_iter=350)) if kind=="lr" else HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=762)
def report(name,score,alt,E,Y,S,c,d):
    ev=E!=Y;truth=ev&(alt==Y);pol={}
    for k,p,r,far,obj in (("strict",.95,.6,.002,"recall"),("stage1",.8,.15,.002,"recall"),("far002",0.,0.,.002,"recall"),("recall50",0.,.5,1.,"precision"),("recall70",0.,.7,1.,"precision")):
        t=select_threshold(score[c],truth[c],ev[c],ev[c].astype(int),S[c],p,r,far,objective=obj,wilson_min=.8 if k=="strict" else 0.)
        pol[k]=None if t is None else dict(threshold=t,cal=measure(score[c],alt[c],E[c],Y[c],S[c],t),dev=measure(score[d],alt[d],E[d],Y[d],S[d],t))
    return dict(arm=name,policies=pol,dev_ap=float(average_precision_score(truth[d],score[d])) if truth[d].any() else None,release_approved=False)
def phys(x,lo,hi,pitch,formant):
    # Time-local spectral shape, periodicity and formant trajectories.
    # First periodic frame relative to window is a proxy, NOT annotated VOT.
    T=len(x)/16000;dur=hi-lo;out=[np.log(max(dur,.001))]
    pt=pitch.xs();hz=pitch.selected_array["frequency"]
    sel=(pt>=lo)&(pt<hi);vo=sel&(hz>=60)&(hz<=450)
    out.extend([float(vo.sum()/max(1,sel.sum())),float(pt[vo][0]-lo) if vo.any() else np.nan])
    for frac in (.15,.35,.5,.65,.85):
        t=lo+dur*frac;at=int(t*16000);y=x[max(0,at-160):min(len(x),at+160)]
        y=np.pad(y,(0,max(0,320-len(y))))[:320];q=abs(np.fft.rfft(y*np.hanning(320),512))**2;hzs=np.arange(len(q))*16000/512
        mass=q.sum();p=q/max(mass,1e-12);mu=float(p@hzs);sd=float(np.sqrt(p@((hzs-mu)**2)))
        out.extend([np.log(np.mean(y*y)+1e-10),float(np.mean(np.signbit(y[1:])!=np.signbit(y[:-1]))),mu,sd,float(p@((hzs-mu)/max(sd,1))**3),float(p[hzs>=4000].sum()),float(p[hzs<1000].sum())])
        f=[formant.get_value_at_time(j,t) for j in (1,2,3)];f0=pitch.get_value_at_time(t)
        valid=np.isfinite(f0) and f0>=60 and f0<=450 and all(np.isfinite(f)) and 150<=f[0]<f[1]<f[2]<=5500
        out.extend(np.log(f).tolist() if valid else [np.nan]*3)
    # Acoustic onset/offset changes relative to neighboring windows.
    for a,b in ((max(0,lo-.04),lo),(hi,min(T,hi+.04))):
        y=x[int(a*16000):int(b*16000)]
        out.append(float(np.log(np.mean(y*y)+1e-10)) if len(y)>8 else np.nan)
    return np.asarray(out,"f")
def physical_bank(root):
    rows=[];seen=set()
    for sp,clips in tree(root):
        for g,a,w in clips:
            h=sha_file(w)
            if h in seen:continue
            seen.add(h);gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"];auto=parse(a.read_text(encoding="utf-8-sig"))
            if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:continue
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768
            if sr!=16000:x=resample_poly(x,16000,sr).astype("f")
            dur=len(x)/16000
            if not .5<=dur<=15 or not np.isfinite(x).all():continue
            snd=parselmouth.Sound(x,sampling_frequency=16000);pitch=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450);fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
            for r,t in zip(gold,auto):
                _,e,y,k,lo,hi=r;al,ah=t[4:]
                if e<0 or y<0 or k not in ("none","substitution"):continue
                if not(0<=lo<hi<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(hi-lo,ah-al)>=.02):continue
                rows.append((e,y,sp,phys(x,lo,min(hi,dur),pitch,fm),phys(x,al,min(ah,dur),pitch,fm)))
        emit("PHYS_PROGRESS",speakers=len({r[2] for r in rows}),positions=len(rows))
    return {k:np.stack([r[i] for r in rows]) for i,k in enumerate(("E","Y","S","G","A"))}
PAIRS=[("IH","IY"),("AE","EH"),("TH","T"),("D","T"),("S","SH"),("R","L")]
def physical_run(D):
    E,Y,S,G,A=[D[k] for k in ("E","Y","S","G","A")];f,c,d=split(S);completed=0
    for aa,bb in PAIRS:
        a,b=IDX[aa],IDX[bb];ff=f[np.isin(Y[f],[a,b])];cc=c[np.isin(E[c],[a,b])];dd=d[np.isin(E[d],[a,b])]
        # Other substitutions remain in the denominator, never relabeled clean.
        emit("PHYS_SUPPORT",pair=[aa,bb],fit=len(ff),cal_errors=int((E[cc]!=Y[cc]).sum()),dev_errors=int((E[dd]!=Y[dd]).sum()),dev_pair_errors=int(((E[dd]!=Y[dd])&np.isin(Y[dd],[a,b])).sum()))
        if len(np.unique(Y[ff]))<2:continue
        for kind in ("lr","hgb"):
            m=model(kind);m.fit(np.concatenate([G[ff],A[ff]]),np.tile(Y[ff],2))
            P=m.predict_proba(A);q=np.zeros((len(E),39));q[:,m.classes_]=P
            alt=np.where(E==a,b,a);score=q[np.arange(len(E)),alt]
            ix=dd[np.isin(Y[dd],[a,b])];ba=float(balanced_accuracy_score(Y[ix],m.classes_[P[ix].argmax(1)])) if len(np.unique(Y[ix]))==2 else None
            r=report(aa+"_"+bb+"_"+kind,score,alt,E,Y,S,cc,dd);r["dev_pair_balanced_accuracy"]=ba
            emit("PHYS_RESULT",**r);completed+=1
    emit("PHYS_TERMINAL",comparisons=completed,release_approved=False,scope="matched substitutions, six pair specialists, periodicity onset proxy not VOT, no controlled minimal-pair recording")
def adaptation(D):
    E,Y,S,H,A=[D[k] for k in ("E","Y","S","H","A")];f,c,d=split(S)
    # Reserve complete utterances for enrollment before looking at labels.
    enroll=np.array([int(hashlib.sha256(("enroll-v1:"+h).encode()).hexdigest()[:8],16)%4==0 for h in H])
    query=~enroll;f,c,d=[j[query[j]] for j in (f,c,d)]
    assert not set(H[enroll])&set(H[query])
    scaler=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler()).fit(A[f]);X=scaler.transform(A).clip(-12,12).astype("f")
    global_mu=np.stack([np.median(X[f[Y[f]==k]],0) for k in range(39)]);assert np.isfinite(global_mu).all()
    refs={}
    for s in sorted(set(S)):
        ix=np.flatnonzero(enroll&(S==s));rng=np.random.default_rng(762);ix=rng.permutation(ix)
        refs[s]=(ix[E[ix]==Y[ix]],ix[E[ix]!=Y[ix]])
    assert min(len(v[0]) for v in refs.values())>=100
    emit("ADAPT_SUPPORT",enrollment_clips=len(set(H[enroll])),query_clips=len(set(H[query])),query_positions=[len(j) for j in (f,c,d)],query_errors=[int((E[j]!=Y[j]).sum()) for j in (f,c,d)],min_clean_reference=min(len(v[0]) for v in refs.values()))
    def transform(n,method,contam):
        Z=X.copy()
        for s,(cl,er) in refs.items():
            k=min(len(er),n//5) if contam else 0
            ix=np.r_[cl[:n-k],er[:k]];res=X[ix]-global_mu[E[ix]]
            shift=(np.mean(res,0) if method=="mean" else np.median(res,0))*n/(n+50)
            # Restrict to a bounded normalized offset, never change label set or model online.
            Z[S==s]-=np.clip(shift,-1,1)
        return Z
    cases=[("baseline",0,"mean",False)]+[(f"{method}_{n}",n,method,False) for method in ("mean","median") for n in (10,30,100)]+[(method+"_contam30",30,method,True) for method in ("mean","median")]
    for tag,n,method,contam in cases:
        Z=X if n==0 else transform(n,method,contam)
        m=LogisticRegression(C=.15,max_iter=350).fit(Z[f],Y[f]);P=np.zeros((len(E),39));P[:,m.classes_]=m.predict_proba(Z);i=np.arange(len(E));can=P[i,E].copy();P[i,E]=-1
        alt=P.argmax(1);score=P[i,alt]*(1-can);r=report(tag,score,alt,E,Y,S,c,d);r["dev_identity"]=float((m.predict(Z[d])==Y[d]).mean());emit("ADAPT_RESULT",**r)
    emit("ADAPT_TERMINAL",comparisons=8,controls=1,release_approved=False,scope="oracle clean enrollment, disjoint utterances, same reused speaker cohort; contamination simulated, not online adaptation")
def selftest():
    x=np.sin(np.arange(16000)*2*np.pi*150/16000).astype("f");s=parselmouth.Sound(x,sampling_frequency=16000)
    f=phys(x,.2,.3,s.to_pitch(),s.to_formant_burg());assert f.shape==(55,) and np.isfinite(f[:2]).all()
    emit("PHYS_SELFTEST",passed=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("physical","adaptive"),required=True);p.add_argument("--selftest",action="store_true");a=p.parse_args();selftest()
    if not a.selftest:
        with tempfile.TemporaryDirectory(prefix="physical-adapt-") as w:
            if a.mode=="physical":physical_run(physical_bank(Path(w)))
            else:adaptation(collect(Path(w)))
