"""Public L2-ARCTIC research: independent spectral experts, boundary jitter,
Praat formant evidence, and phone-derived phonological group auxiliaries.
CC BY-NC 4.0 research only; aggregate metrics, no exported recordings/models.
"""
import argparse, collections, json
from pathlib import Path
import numpy as np
import parselmouth
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,acquire,acoustic,evaluate
GROUPS=[set(s.split()) for s in [
"AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW",
"B D G JH L M N NG R V W Y Z ZH DH",
"P B T D K G","F V TH DH S Z SH ZH HH","M N NG","CH JH",
"IY IH EY EH AE Y","UW UH OW AO W","AW AY EY OW OY"]]
ATTR=np.array([[p in s for s in GROUPS] for p in PHONES],dtype=float)
VOWELS=GROUPS[0]
def physical(x,lo,hi,pitch,formant):
    dur=hi-lo;times=pitch.xs();hz=pitch.selected_array["frequency"]
    # Only periodic frames; no inferred articulator location or VOT labels.
    h=hz[(times>=lo)&(times<hi)&(hz>=60)&(hz<=450)]
    if len(h)>=2:
        allh=hz[(hz>=60)&(hz<=450)]
        relative=float(12*np.log2(np.median(h)/np.median(allh)))
    else:relative=np.nan
    f=[]
    for t in np.linspace(lo+.25*dur,hi-.25*dur,3):
        p=pitch.get_value_at_time(float(t))
        v=[formant.get_value_at_time(j,float(t)) for j in (1,2,3)]
        if np.isfinite(p) and 60<=p<=450 and all(np.isfinite(v)) and 150<=v[0]<v[1]<v[2]<=5000:f.append(v)
    if len(f)>=2:
        med=np.median(f,axis=0);v=[float(np.log(med[0])),float(np.log(med[1]/med[0])),float(np.log(med[2]/med[1]))]
    else:v=[np.nan]*3
    # No absolute F0 in identity prediction; relative F0 is only auxiliary.
    return np.array([relative,len(h)/max(1,((times>=lo)&(times<hi)).sum()),*v],dtype=float)
def all_features(x,lo,hi,pitch,formant):
    core=acoustic(x,lo,hi)
    dur=len(x)/16000
    extra=np.r_[acoustic(x,max(0,lo-.01),min(dur,hi+.01)),acoustic(x,max(0,lo-.025),min(dur,hi+.025))]
    return np.r_[core,extra,physical(x,lo,hi,pitch,formant)]
def collect(files):
    data=[];excluded=collections.Counter();measure=collections.Counter()
    for i,(g,a,w,sp) in enumerate(files):
        gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"];auto=parse(a.read_text(encoding="utf-8-sig"))
        if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:excluded["sequence"]+=1;continue
        sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:excluded["audio"]+=1;continue
        x=x.astype("f")/32768
        if sr!=16000:x=resample_poly(x,16000,sr)
        duration=len(x)/16000
        if not .5<=duration<=15:excluded["length"]+=1;continue
        snd=parselmouth.Sound(x,sampling_frequency=16000)
        p=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
        fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
        for r,t in zip(gold,auto):
            _,e,y,k,lo,hi=r;al,ah=t[4:]
            if e<0 or y<0 or k not in ("none","substitution"):continue
            if not(0<=lo<hi<=duration+.0001 and 0<=al<ah<=duration+.0001 and min(hi-lo,ah-al)>=.02):continue
            hi=min(hi,duration);ah=min(ah,duration)
            gfeat=all_features(x,lo,hi,p,fm);afeat=all_features(x,al,ah,p,fm)
            if PHONES[e] in VOWELS:
                measure["vowel_expected"]+=1;measure["vowel_auto_formant_supported"]+=np.isfinite(afeat[-3:]).all()
            # Deterministic +/-10 ms perturbation, fit speakers only.
            shifts=[]
            if SPLIT[sp]=="fit":
                for shift in (-.01,.01):
                    l=max(0,lo+shift);h=min(duration,hi+shift)
                    shifts.append(all_features(x,l,h,p,fm) if h-l>=.02 else gfeat)
            else:shifts=[gfeat,gfeat]
            data.append((e,y,sp,gfeat,afeat,*shifts))
        if (i+1)%40==0:print("PHYSICAL_CLIPS",i+1,len(data),flush=True)
    print("PHYSICAL_SUPPORT",json.dumps(dict(measure={k:int(v) for k,v in measure.items()},excluded=excluded,positions=len(data))),flush=True)
    return np.array([r[0] for r in data]),np.array([r[1] for r in data]),np.array([r[2] for r in data]),*[np.stack([r[i] for r in data]) for i in range(3,7)]
def predict(X,Y,T,aux):
    sc=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler())
    z=sc.fit_transform(X);t=sc.transform(T)
    out=np.zeros((len(T),39))
    for j in range(39):
        yy=Y==j
        if yy.sum()<8 or (~yy).sum()<8:continue
        m=LogisticRegression(max_iter=150,class_weight="balanced",C=.3).fit(z,yy)
        out[:,j]=m.predict_proba(t)[:,1]
    if aux:
        q=[]
        for j in range(ATTR.shape[1]):
            yy=ATTR[Y,j]
            if len(set(yy))<2:q.append(np.full(len(T),yy[0]));continue
            m=LogisticRegression(max_iter=150,class_weight="balanced",C=.3).fit(z,yy)
            q.append(m.predict_proba(t)[:,1])
        probs=np.stack(q,axis=1)
        # Fixed compatibility factor. Labels derived from perceived phone, not physical annotations.
        compatibility=np.exp(np.log(np.clip(np.where(ATTR[None,:,:]>0,probs[:,None,:],1-probs[:,None,:]),.01,1)).mean(2))
        out=out*compatibility
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    E,Y,S,G,A,L,R=collect(acquire(a.work,20))
    split=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(split==k) for k in ("fit","cal","dev")]
    assert min(map(len,(f,c,d)))>0
    assert all((E[i]!=Y[i]).sum()>=5 for i in (f,c,d))
    for name,width,jitter,aux in [
        ("base_51",51,False,False),("multiwindow_153",153,False,False),
        ("multiwindow_jitter",153,True,False),("physical_158",158,False,False),
        ("physical_jitter",158,True,False),("phonological_aux",158,False,True),
        ("physical_jitter_aux",158,True,True)]:
        x=G[f,:width];y=Y[f]
        if jitter:x=np.vstack([x,L[f,:width],R[f,:width]]);y=np.tile(y,3)
        pr=predict(x,y,A[np.r_[c,d],:width],aux);pred=pr.argmax(1)
        print("PHYSICAL_IDENTITY",json.dumps(dict(arm=name,fit_positions=len(y),dev_identity=float((pred[len(c):]==Y[d]).mean()),exact_sub_top1=int(((E[d]!=Y[d])&(pred[len(c):]==Y[d])).sum()),errors=int((E[d]!=Y[d]).sum()))),flush=True)
        evaluate(name,pr[:len(c)].max(1),pred[:len(c)],pr[len(c):].max(1),pred[len(c):],E,Y,S,c,d)
if __name__=="__main__":main()
