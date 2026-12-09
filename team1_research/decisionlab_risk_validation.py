"""DecisionLab robustness and cross-corpus validation.
L2-ARCTIC (CC BY-NC) + adult SpeechOcean762 TRAIN (CC BY 4.0).
Both development corpora have been used before; not independent final test.
Noise, bandwidth and clipping are simulated. Labels stay fixed; results are
sensitivity analyses, not real-device ground truth. No weights/audio exported.
"""
import argparse,collections,hashlib,json,io
from pathlib import Path
import numpy as np
import torch,parselmouth
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.stats import beta
from huggingface_hub import hf_hub_download
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,VOWELS
from physical_multiscale import all_features
from full_l2_target_experts import tree,sha_file
from full_verified_parquet_bank import bank,TRAIN_SHA
from decisionlab_score_audit import DIRECTIONS,choose,stats,cluster_ci
from decisionlab_context_experts import positions,word_spans

TARGETS={IDX[k]:IDX[j] for k,j in DIRECTIONS}
CONDITIONS=("clean","noise20","noise10","bandwidth","clip")
def perturb(x,seed):
    rng=np.random.default_rng(seed);noise=rng.normal(size=len(x))
    rms=np.sqrt(np.mean(x.astype("d")**2));noise=noise/max(np.sqrt(np.mean(noise**2)),1e-9)
    # Deterministic paired simulations, not measurements from devices.
    band=resample_poly(resample_poly(x,1,2),2,1)[:len(x)]
    if len(band)<len(x):band=np.pad(band,(0,len(x)-len(band)))
    return dict(clean=x,noise20=(x+noise*rms*.1).astype("f"),noise10=(x+noise*rms*10**(-10/20)).astype("f"),bandwidth=band.astype("f"),clip=np.clip(x,-.3,.3).astype("f"))
def features(x,auto,ids):
    snd=parselmouth.Sound(x,sampling_frequency=16000)
    p=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
    fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
    return np.stack([all_features(x,auto[j][4],min(auto[j][5],len(x)/16000),p,fm) for j in ids]).astype("f")
def collect(root):
    rows=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        for g,a,w in clips:
            h=sha_file(w)
            if h in seen:
                if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
                continue
            seen[h]=sp;audit["scanned"]+=1
            tx=a.read_text(encoding="utf-8-sig");auto=parse(tx)
            gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"]
            if not auto or [r[0] for r in auto]!=[r[0] for r in gold]:audit["mismatch"]+=1;continue
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768.
            if sr!=16000:x=resample_poly(x,16000,sr)
            if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
            ids=[i for i,(r,t) in enumerate(zip(gold,auto)) if r[1] in TARGETS and r[2]>=0 and r[3] in ("none","substitution") and 0<=t[4]<t[5]<=len(x)/16000+.0001 and t[5]-t[4]>=.02]
            if not ids:continue
            audio=perturb(x,int(h[:8],16)) if SPLIT[sp]=="dev" else dict(clean=x)
            bank={k:features(v,auto,ids) for k,v in audio.items()}
            pos=positions(auto,word_spans(tx))
            for z,i in enumerate(ids):
                e,y=gold[i][1:3]
                # Intervocalic medial is a reference-context stratum, not gold flap.
                prev=auto[i-1][0] if i else "";nxt=auto[i+1][0] if i+1<len(auto) else ""
                variant=pos[i]==2 and prev in VOWELS and nxt in VOWELS and e in (IDX["D"],IDX["T"])
                rows.append((e,y,sp,h,variant,*[bank[k][z] if k in bank else np.full(158,np.nan,dtype="f") for k in CONDITIONS]))
            audit["used_clips"]+=1
        print("ROBUST_PROGRESS",json.dumps(dict(rows=len(rows),clips=audit["used_clips"])),flush=True)
    assert rows
    z={k:np.array([r[i] for r in rows]) for i,k in enumerate(("E","Y","S","H","variant"))}
    for i,k in enumerate(CONDITIONS):z[k]=np.stack([r[5+i] for r in rows])
    print("ROBUST_BANK",json.dumps(dict(audit=audit,positions=len(rows),speakers=len(set(z["S"])))),flush=True)
    return z
def model():
    return make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True),StandardScaler(),LogisticRegression(C=.1,max_iter=400))
def label(E,Y,k,j):
    return np.where(Y==k,0,np.where(Y==j,1,2))
def prob(m,x):
    if 1 not in m.classes_:return np.zeros(len(x))
    return m.predict_proba(x)[:,list(m.classes_).index(1)]
def risk(score,event,clean,S,t):
    # Exact one-sided speaker-level binomial bound on ANY incorrect alert.
    # Cannot be interpreted as a bound on per-phone precision or as final
    # deployment assurance (development reused and speakers few).
    speakers=np.unique(S);alert=np.isfinite(score)&(score>=t)
    n=len(speakers);bad=sum(bool((alert&(S==s)&~event).any()) for s in speakers)
    upper=float(beta.ppf(.95,bad+1,n-bad)) if bad<n else 1.
    return dict(speakers=n,speakers_with_incorrect_alert=int(bad),upper_95_any_incorrect_alert_per_speaker=upper,
        scope="exploratory exact binomial speaker-level bound; not precision guarantee")
def evaluate(name,score,event,clean,S,t):
    return dict(condition=name,metrics=stats(score,event,event,clean,S,t),
        cluster_ci=cluster_ci(score,event,event,clean,S,t,n=500),risk=risk(score,event,clean,S,t))
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    lroot=a.work/"l2";lroot.mkdir();L=collect(lroot)
    sroot=a.work/"speech";sroot.mkdir()
    path=Path(hf_hub_download("mispeech/speechocean762","data/train-00000-of-00001.parquet",repo_type="dataset",revision="06385584fad212b26134c656fdd3ccf9f093f33e",token=False,cache_dir=a.work/"cache"))
    O=bank(path,sroot)
    assert L["clean"].shape[1]==O["B"].shape[1]==158
    assert not(set(L["H"])&set(O["H"]))
    lp=np.array([SPLIT[s] for s in L["S"]])
    u=sorted(set(O["S"]),key=lambda s:hashlib.sha256(("partial-v1:"+s).encode()).digest());n=len(u)
    # Keep the pre-existing SpeechOcean speaker partitions; prefix namespaces.
    op=np.full(len(O["S"]),"dev")
    op[np.isin(O["S"],u[:int(.6*n)])]="fit";op[np.isin(O["S"],u[int(.6*n):int(.8*n)])]="cal"
    for k,j in TARGETS.items():
        def parts(d,split):return [np.flatnonzero((d["E"]==k)&(split==z)) for z in ("fit","cal","dev")]
        f,c,d=parts(L,lp);of,oc,od=parts(O,op)
        ly=label(L["E"],L["Y"],k,j);oy=label(O["E"],O["Y"],k,j)
        print("ROBUST_SUPPORT",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],l2=[[int((ly[i]==z).sum()) for z in (0,1,2)] for i in (f,c,d)],speech_ocean=[[int((oy[i]==z).sum()) for z in (0,1,2)] for i in (of,oc,od)])),flush=True)
        if len(set(ly[f]))<3 or (ly[c]==1).sum()<3 or (ly[d]==1).sum()<3:continue
        for mode in ("l2_only","l2_plus_speechocean_fit"):
            if mode=="l2_only":X=L["clean"][f];y=ly[f]
            else:X=np.vstack([L["clean"][f],O["B"][of]]);y=np.r_[ly[f],oy[of]]
            m=model().fit(X,y)
            cs=prob(m,L["clean"][c]);event=ly[c]==1;clean=ly[c]==0
            gate,front=choose(cs,event,event,clean,L["S"][c],goal=.95,far=.002,min_alerts=20)
            intermediate,_=choose(cs,event,event,clean,L["S"][c],goal=.85,far=.002,min_alerts=20)
            for policy,point in (("strict",gate),("intermediate",intermediate),("far_frontier",front)):
                if point is None:
                    print("ROBUST_NO_THRESHOLD",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],arm=mode,policy=policy)),flush=True)
                    continue
                t=point[0];ev=ly[d]==1;cl=ly[d]==0
                for condition in CONDITIONS:
                    out=evaluate(condition,prob(m,L[condition][d]),ev,cl,L["S"][d],t)
                    print("ROBUST_RESULT",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],arm=mode,policy=policy,threshold=t,**out,release_approved=False)),flush=True)
                # Existing development corpus, not final independent validation.
                if len(od):
                    out=evaluate("cross_corpus_speechocean_dev",prob(m,O["B"][od]),oy[od]==1,oy[od]==0,O["S"][od],t)
                    print("ROBUST_RESULT",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],arm=mode,policy=policy,threshold=t,**out,release_approved=False)),flush=True)
                v=d[L["variant"][d]]
                if len(v):
                    print("ROBUST_VARIATION_CONTEXT",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],arm=mode,policy=policy,events=int((ly[v]==1).sum()),clean=int((ly[v]==0).sum()),metrics=stats(prob(m,L["clean"][v]),ly[v]==1,ly[v]==1,ly[v]==0,L["S"][v],t),scope="reference intervocalic medial; not verified flaps")),flush=True)
    print("ROBUST_COMPLETE",json.dumps(dict(scope="paired simulated noise and reused cross-corpus development",release_approved=False)),flush=True)
if __name__=="__main__":main()
