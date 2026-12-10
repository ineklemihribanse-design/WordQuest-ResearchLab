"""L2-only fit and calibration, EpaDB cross-corpus observed identity test.
Uses original public NC research repository, not gated mirror.
EpaDB previously used elsewhere in this project; not a project-wide sealed holdout.
Both domains use human-marked spans for the like-for-like identity comparison.
No error-diagnosis FAR claim, no restricted data/weights exported.
"""
import argparse,collections,hashlib,json,math,subprocess,tempfile,re
from pathlib import Path
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from full_l2_target_experts import collect,sha_file
from learner_boundary_experts import PHONES,IDX,SPLIT
from physical_multiscale import all_features
PIN="c697e2994d227e8fd7d48bc014e12777a0292424"
def emit(tag,**kw):print(tag,json.dumps(kw,allow_nan=False),flush=True)
def epa(root,seen_l2):
    subprocess.run(["git","init","-q",str(root)],check=True)
    def git(*args,**kw):return subprocess.run(["git","-C",str(root),*args],check=True,**kw)
    git("remote","add","origin","https://github.com/donggangj/EpaDB.git")
    git("fetch","--depth=1","origin",PIN,timeout=900)
    assert subprocess.check_output(["git","-C",str(root),"rev-parse","FETCH_HEAD"],text=True).strip()==PIN
    git("checkout","--detach","FETCH_HEAD",stdout=subprocess.DEVNULL)
    audit=collections.Counter();X=[];Y=[];S=[];seen={}
    files=sorted((root/"test").rglob("*"))
    for p in files:
        if p.suffix.lower()!=".textgrid" or p.parent.name.lower()!="annotations_1":continue
        sp=p.parent.parent;w=next((x for x in (sp/"waveforms").glob(p.stem+".*") if x.suffix.lower()==".wav"),None)
        if w is None:audit["missing_audio"]+=1;continue
        h=sha_file(w)
        if h in seen_l2:audit["cross_corpus_exact_hash_overlap"]+=1;continue
        if h in seen:audit["duplicate_audio"]+=1;continue
        seen[h]=sp.name
        try:
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:audit["unsupported_wave"]+=1;continue
            x=x.astype("f")/32768
            if sr!=16000:
                g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g).astype("f")
            dur=len(x)/16000
            if not .5<=dur<=15 or not np.isfinite(x).all():continue
            tg=parselmouth.Data.read(str(p))
            tier=next(i for i in range(1,call(tg,"Get number of tiers")+1) if call(tg,"Get tier name",i).strip().lower()=="annotation")
            snd=parselmouth.Sound(x,sampling_frequency=16000)
            pitch=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
            fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
            for j in range(1,call(tg,"Get number of intervals",tier)+1):
                raw=call(tg,"Get label of interval",tier,j).strip()
                label=re.sub(r"[012]$","",raw)
                if label not in IDX:audit["extended_silence_or_unknown"]+=1;continue
                lo=call(tg,"Get start time of interval",tier,j);hi=call(tg,"Get end time of interval",tier,j)
                if not(0<=lo<hi<=dur+.0001 and hi-lo>=.02):audit["invalid_span"]+=1;continue
                X.append(all_features(x,lo,min(hi,dur),pitch,fm));Y.append(IDX[label]);S.append(sp.name)
            audit["clips"]+=1
        except (ValueError,RuntimeError,StopIteration,IndexError) as e:audit["parse_"+type(e).__name__]+=1
    assert len(set(S))>=3 and len(Y)>=1000
    emit("CROSS_BANK",corpus="EpaDB official test",revision=PIN,speakers=len(set(S)),positions=len(Y),audit=dict(audit),scope="manual observed identity only")
    return np.stack(X).astype("f"),np.array(Y),np.array(S)
def metric(p,y,s,t):
    a=p.max(1)>=t;pred=p.argmax(1);good=a&(pred==y);n=int(a.sum())
    return dict(positions=len(y),accepted=n,correct=int(good.sum()),precision=int(good.sum())/n if n else None,coverage=n/len(y),identity_accuracy=float((pred==y).mean()),speakers=len(set(s[a])))
def run(root):
    l=root/"l2";l.mkdir();D=collect(l);E,Y,S,G=[D[k] for k in ("E","Y","S","G")]
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert [len(set(S[i])) for i in (f,c,d)]==[12,6,6]
    ep=root/"epa";ep.mkdir();X,Q,R=epa(ep,set(D["H"]))
    assert X.shape[1]==G.shape[1]
    pairs=[("IH","IY"),("TH","T"),("AE","EH")]
    for name,fit in (("all_observed",f),("clean_only",f[E[f]==Y[f]])):
        assert set(Y[fit])==set(range(39))
        for kind in ("lr","hgb"):
            if kind=="lr":m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.2,max_iter=250))
            else:m=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,l2_regularization=5,random_state=762)
            m.fit(G[fit],Y[fit]);assert np.array_equal(m.classes_,np.arange(39))
            pc,pd,pe=map(m.predict_proba,(G[c],G[d],X))
            options=[]
            for t in np.unique(np.r_[np.linspace(0,1,201),np.quantile(pc.max(1),np.linspace(.5,1,201))]):
                mcal=metric(pc,Y[c],S[c],t)
                if mcal["accepted"]>=20 and mcal["precision"]>=.95 and mcal["speakers"]>=3:options.append((t,mcal))
            t,mc=max(options,key=lambda q:q[1]["coverage"]) if options else (1.01,metric(pc,Y[c],S[c],1.01))
            results=[]
            for a,b in pairs:
                k,j=IDX[a],IDX[b];ix=np.isin(Q,[k,j]);support={a:int((Q==k).sum()),b:int((Q==j).sum())}
                if not all(support.values()):results.append(dict(pair=[a,b],support=support,status="insufficient"));continue
                pr=np.array([k,j])[pe[ix][:,[k,j]].argmax(1)]
                results.append(dict(pair=[a,b],support=support,forced_choice_accuracy=float((pr==Q[ix]).mean()),balanced_accuracy=float(np.mean([(pr[Q[ix]==u]==u).mean() for u in (k,j)]))))
            emit("CROSS_RESULT",arm=name+"_"+kind,threshold=float(t),calibration=mc,development=metric(pd,Y[d],S[d],t),external=metric(pe,Q,R,t),external_pair_identity=results,cal_gate=bool(options),release_approved=False)
    emit("CROSS_TERMINAL",comparisons=4,external_corpus="EpaDB",scope="not globally unseen; manual-span identity transfer, not end-to-end mispronunciation diagnosis",release_approved=False)
if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="cross-corpus-") as w:run(Path(w))
