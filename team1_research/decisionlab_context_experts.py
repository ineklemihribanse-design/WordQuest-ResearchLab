"""DecisionLab directional context specialists and crossfit A/B fusion.
Human labels supervise clean / target alternative / other errors.
Automatic boundaries and reference context only at inference.
VOT-like measurements are proxies, not manually verified VOT.
Optional vowel normalization uses disjoint unlabeled enrollment utterances.
L2-ARCTIC research only; no record-level exports or model redistribution.
"""
import argparse,collections,hashlib,json,re
from pathlib import Path
import numpy as np
import parselmouth,torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,INTERVAL,VOWELS
from b_subregion_rival import three
from full_l2_target_experts import tree,sha_file
from ctc_event_hard_negatives import get_model,ctc
from decisionlab_score_audit import DIRECTIONS,report,choose,stats

TARGETS={IDX[k]:IDX[j] for k,j in DIRECTIONS}
def word_spans(text):
    tier=re.split(r'name\s*=\s*"words"',text,flags=re.I)
    if len(tier)!=2:return []
    return [(float(l),float(h)) for l,h,label in INTERVAL.findall(tier[1].split("item [",1)[0]) if label.strip().lower() not in ("","sil","sp","spn")]
def positions(auto,words):
    # Unique word interval containing each automatic phone midpoint.
    belongs=[]
    for r in auto:
        center=(r[4]+r[5])/2
        ids=[i for i,(l,h) in enumerate(words) if l<=center<h]
        belongs.append(ids[0] if len(ids)==1 else -1)
    result=[]
    for i,w in enumerate(belongs):
        if w<0:result.append(0);continue
        prev=i>0 and belongs[i-1]==w
        nxt=i+1<len(belongs) and belongs[i+1]==w
        result.append(2 if prev and nxt else 1 if nxt else 3 if prev else 4)
    return result # 0 unknown, 1 initial, 2 medial, 3 final, 4 singleton
def good_formants(p,f,t):
    hz=p.get_value_at_time(float(t));v=np.array([f.get_value_at_time(k,float(t)) for k in (1,2,3)])
    if not(np.isfinite(hz) and 60<=hz<=450 and np.isfinite(v).all() and 150<=v[0]<v[1]<v[2]<=5000):
        return np.full(3,np.nan)
    return np.log(v)
def med(a):
    a=np.asarray(a);a=a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else np.nan
def trajectory(p,f,lo,hi):
    return np.stack([good_formants(p,f,t) for t in np.linspace(lo+(hi-lo)*.15,hi-(hi-lo)*.15,5)])
def profile(samples):
    # Only disjoint enrollment audio, automatic expected categories, no gold.
    if len(samples)<30 or len({k for k,_ in samples})<5:return None
    z=np.stack([v for _,v in samples])
    z=z[np.isfinite(z).all(1)]
    if len(z)<30:return None
    # Lobanov-style log-formant standardization; not classical Hz Lobanov.
    mu=z.mean(0);sd=z.std(0)
    if (sd<.025).any():return None
    return mu,sd
def vowel_features(q,prof):
    # Absolute trajectory + ratios and movement. Missingness remains explicit.
    rel=np.c_[q[:,1]-q[:,0],q[:,2]-q[:,1]]
    raw=np.r_[q.reshape(-1),rel.reshape(-1),np.diff(q,axis=0).reshape(-1)]
    normalized=np.full(q.shape,np.nan) if prof is None else (q-prof[0])/prof[1]
    return raw,normalized.reshape(-1)
def burst_voicing_proxy(x,p,lo,hi):
    dur=len(x)/16000
    times=np.arange(max(.008,lo-.025),min(dur-.008,hi+.075),.005)
    if len(times)<6:return np.full(6,np.nan)
    centers=np.rint(times*16000).astype(int)
    frames=x[centers[:,None]+np.arange(-128,128)]
    power=abs(np.fft.rfft(frames*np.hanning(256),256))**2
    high=np.log(power[:,40:].sum(1)+1e-9)
    energy=np.log(np.mean(frames**2,axis=1)+1e-9)
    flux=np.r_[0,np.diff(high)]
    near=(times>=lo-.01)&(times<=hi+.015)
    if not near.any():return np.full(6,np.nan)
    i=int(np.argmax(np.where(near,flux,-np.inf)))
    # Reject weak/ambiguous release cues. This is NOT a labeled release detector.
    valid=flux[i]>1.5 and energy[i]>np.median(energy)-2
    hz=np.array([p.get_value_at_time(float(t)) for t in times])
    voiced=np.isfinite(hz)&(hz>=60)&(hz<=450)
    post=np.flatnonzero((times>=times[i])&voiced&np.r_[voiced[1:],False])
    interval=float(times[post[0]]-times[i]) if valid and len(post) else np.nan
    inside=(times>=lo)&(times<=hi)
    before=(times>=lo)&(times<times[i])
    return np.array([interval,float(flux[i]) if valid else np.nan,float(voiced[inside].mean()) if inside.any() else np.nan,
        float(voiced[before].mean()) if before.any() else np.nan,float(valid),med(energy[inside])])
def context(x,p,f,auto,i,pos,prof):
    r=auto[i];lo,hi=r[4:6];dur=len(x)/16000;hi=min(hi,dur)
    prev=auto[i-1] if i>0 else None;nxt=auto[i+1] if i+1<len(auto) else None
    pe=prev[1] if prev else -1;ne=nxt[1] if nxt else -1
    pd=prev[5]-prev[4] if prev else np.nan;nd=nxt[5]-nxt[4] if nxt else np.nan
    pv=pe>=0 and PHONES[pe] in VOWELS;nv=ne>=0 and PHONES[ne] in VOWELS
    q=trajectory(p,f,lo,hi);raw,norm=vowel_features(q,prof)
    # reference-based context; intervocalic medial D/T is only a variation flag
    # (not a claim of a true flap).
    v=burst_voicing_proxy(x,p,lo,hi) if r[1] in (IDX["D"],IDX["T"]) else np.full(6,np.nan)
    info=np.r_[np.eye(5)[pos],np.eye(40)[pe+1],np.eye(40)[ne+1],
        pd,nd,pd if pv else np.nan,nd if nv else np.nan,hi-lo,
        (hi-lo)/pd if np.isfinite(pd) and pd>0 else np.nan,float(pv),float(nv),float(pos==2 and pv and nv),v]
    return np.r_[raw,info],norm
def acoustic_a(logits,lp,centers,auto,i,tid,blank):
    e=auto[i][1];j=TARGETS[e];lo,hi=auto[i][4:6]
    ids=np.flatnonzero((centers>=lo-.01)&(centers<hi+.01))
    if not len(ids):ids=np.array([np.argmin(abs(centers-(lo+hi)/2))])
    h=logits[ids][:,tid];p=lp[ids][:,tid]
    diff=h[:,j]-h[:,e];other=np.delete(h,[e,j],axis=1).max(1)
    local=np.nan
    left=max(0,i-1);right=min(len(auto),i+2)
    seq=[a[1] for a in auto[left:right]]
    if min(seq)>=0:
        q=np.flatnonzero((centers>=max(0,auto[left][4]-.015))&(centers<=auto[right-1][5]+.015))
        if len(q)>=3:
            ref=tid[seq].tolist();alt=ref.copy();alt[i-left]=int(tid[j])
            u,v=ctc(lp[q],ref,blank),ctc(lp[q],alt,blank)
            if np.isfinite(u) and np.isfinite(v):local=(v-u)/len(q)
    return np.r_[diff.mean(),diff.max(),np.quantile(diff,[.1,.5,.9]),(h[:,j]-other).mean(),p[:,j].mean(),p[:,e].mean(),
        np.exp(p[:,j]).max(),np.exp(p[:,e]).max(),np.exp(lp[ids,blank]).mean(),local,
        np.mean(p.argmax(1)==j),np.mean(p.argmax(1)==e),len(ids)]
def read(w):
    sr,x=wavfile.read(w)
    if x.ndim!=1 or x.dtype!=np.int16:return None
    x=x.astype("f")/32768.
    if sr!=16000:x=resample_poly(x,16000,sr)
    if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():return None
    return x
def measures(x):
    snd=parselmouth.Sound(x,sampling_frequency=16000)
    return snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450),snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
def collect(root):
    ex,m,tid,blank,stride,rec=get_model();rows=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        # deterministic disjoint enrollment subset. All models use the same
        # non-enrollment cohort; enrollment never contributes to labels.
        enroll=[];eval_clips=[]
        for g,a,w in clips:
            h=sha_file(w)
            if h in seen:
                if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
                continue
            seen[h]=sp
            if int(hashlib.sha256(("decision-enroll-v1:"+h).encode()).hexdigest()[:8],16)%5==0:enroll.append((g,a,w))
            else:eval_clips.append((g,a,w))
        sample=[]
        for _,a,w in enroll:
            auto=parse(a.read_text(encoding="utf-8-sig"));x=read(w)
            if x is None:continue
            p,f=measures(x)
            for r in auto:
                if r[1]<0 or PHONES[r[1]] not in VOWELS or not(0<=r[4]<r[5]<=len(x)/16000+.001):continue
                q=good_formants(p,f,(r[4]+r[5])/2)
                if np.isfinite(q).all():sample.append((r[1],q))
        prof=profile(sample);audit["enrollment_clips"]+=len(enroll);audit["supported_profiles"]+=prof is not None
        n=0
        for g,a,w in eval_clips:
            audit["scanned_eval"]+=1
            auto_text=a.read_text(encoding="utf-8-sig")
            auto=parse(auto_text);gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"]
            if not auto or [r[0] for r in auto]!=[r[0] for r in gold]:audit["mismatch"]+=1;continue
            x=read(w)
            if x is None:continue
            dur=len(x)/16000
            eligible=[i for i,(r,t) in enumerate(zip(gold,auto)) if r[1] in TARGETS and r[2]>=0 and r[3] in ("none","substitution") and 0<=t[4]<t[5]<=dur+.0001 and t[5]-t[4]>=.02]
            if not eligible:continue
            p,f=measures(x);pos=positions(auto,word_spans(auto_text))
            with torch.inference_mode():
                logits=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].numpy()
            lp=logits-logsumexp(logits,axis=1,keepdims=True)
            centers=(np.arange(len(lp))*stride+(rec-1)/2)/16000
            for i in eligible:
                r=auto[i];e=r[1];y=gold[i][2]
                b=three(x,r[4],min(r[5],dur),p,f)
                ctx,normal=context(x,p,f,auto,i,pos[i],prof)
                aa=acoustic_a(logits,lp,centers,auto,i,tid,blank)
                rows.append((e,y,sp,pos[i],b,ctx,normal,aa))
                audit["known_word_position"]+=pos[i]>0
                audit["valid_normalization"]+=np.isfinite(normal).any()
                n+=1
        print("CONTEXT_PROGRESS",json.dumps(dict(rows=len(rows),new_positions=n,profiles=audit["supported_profiles"],enrollment_clips=audit["enrollment_clips"])),flush=True)
    assert rows
    data=dict(E=np.array([r[0] for r in rows]),Y=np.array([r[1] for r in rows]),S=np.array([r[2] for r in rows]),P=np.array([r[3] for r in rows]))
    for k,j in (("B",4),("C",5),("N",6),("A",7)):data[k]=np.stack([r[j] for r in rows]).astype("f")
    print("CONTEXT_BANK",json.dumps(dict(audit={k:int(v) for k,v in audit.items()},rows=len(rows),speakers=len(set(data["S"])),scope="disjoint enrollment; automatic reference context; reused dev; no verified VOT")),flush=True)
    return data
def make(kind):
    if kind=="hgb":return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=12,l2_regularization=5,random_state=762)
    return make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True),StandardScaler(),LogisticRegression(C=.1,max_iter=400))
def predict(model,X):
    p=np.zeros((len(X),3));p[:,model.classes_]=model.predict_proba(X)
    return p
def run_direction(data,k,j):
    mask=data["E"]==k
    E,Y,S,P,B,C,N,A=[data[x][mask] for x in ("E","Y","S","P","B","C","N","A")]
    # Explicit 3 classes: correct, target error, and other observed error.
    y=np.where(Y==k,0,np.where(Y==j,1,2))
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==v) for v in ("fit","cal","dev")]
    if min((y[i]==1).sum() for i in (f,c,d))<3 or len(set(y[f]))<3:
        print("CONTEXT_INSUFFICIENT",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],errors=[int((y[i]==1).sum()) for i in (f,c,d)])),flush=True);return
    print("CONTEXT_DIRECTION",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],counts=[[int((y[i]==v).sum()) for v in (0,1,2)] for i in (f,c,d)],speakers=[len(set(S[i])) for i in (f,c,d)])),flush=True)
    feats={"B_base":B,"B_context":np.c_[B,C],"B_context_enrollment":np.c_[B,C,N],"A_frozen_logit_ctc":A,"B_context_hgb":np.c_[B,C],"AB_feature_fusion":np.c_[B,C,A]}
    probs={}
    for name,X in feats.items():
        kind="hgb" if name.endswith("hgb") else "lr"
        model=make(kind).fit(X[f],y[f])
        out=np.zeros((len(E),3));out[np.r_[c,d]]=predict(model,X[np.r_[c,d]])
        probs[name]=out
        report(name,out[:,1],np.full(len(E),j),E,Y,S,c,d,"direction_multiclass",(k,j))
    # Learned score fusion: meta training from held-out fit speakers only.
    base=[("B",np.c_[B,C]),("A",A)]
    oof=[];held=[]
    for _,X in base:
        p=np.zeros((len(f),3));cover=np.zeros(len(f),int)
        for tr,va in GroupKFold(3).split(f,groups=S[f]):
            model=make("lr").fit(X[f[tr]],y[f[tr]])
            p[va]=predict(model,X[f[va]]);cover[va]+=1
        assert np.all(cover==1)
        m=make("lr").fit(X[f],y[f])
        oof.append(p);held.append(predict(m,X[np.r_[c,d]]))
    meta=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300)).fit(np.hstack(oof),y[f])
    score=np.zeros(len(E));score[np.r_[c,d]]=predict(meta,np.hstack(held))[:,1]
    front=report("AB_speaker_crossfit_fusion",score,np.full(len(E),j),E,Y,S,c,d,"direction_multiclass",(k,j))
    if front:
        t=front[0]
        for p in range(5):
            v=d[P[d]==p]
            if not len(v):continue
            event=y[v]==1;clean=y[v]==0
            print("CONTEXT_POSITION",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],position=["unknown","initial","medial","final","singleton"][p],events=int(event.sum()),clean=int(clean.sum()),other=int((y[v]==2).sum()),metrics=stats(score[v],event,event,clean,S[v],t))),flush=True)
    # Temperature-like scalar calibration tested via fitted logistic mapping of
    # binary log-odds (Platt), not claimed to improve rank order.
    cal=np.clip(score[c],1e-6,1-1e-6);dev=np.clip(score[d],1e-6,1-1e-6)
    if len(set(y[c]==1))==2:
        from sklearn.metrics import brier_score_loss,log_loss
        lr=LogisticRegression(C=10.).fit(np.log(cal/(1-cal))[:,None],y[c]==1)
        p=lr.predict_proba(np.log(dev/(1-dev))[:,None])[:,1]
        print("CONTEXT_CALIBRATION",json.dumps(dict(expected=PHONES[k],alternative=PHONES[j],method="Platt on calibration; dev probability assessment, not threshold tuning",before_brier=float(brier_score_loss(y[d]==1,dev)),after_brier=float(brier_score_loss(y[d]==1,p)),before_logloss=float(log_loss(y[d]==1,dev,labels=[False,True])),after_logloss=float(log_loss(y[d]==1,p,labels=[False,True])))),flush=True)
def selftest():
    a=[("D",IDX["D"],IDX["D"],"none",0.,.1),("AE",IDX["AE"],IDX["AE"],"none",.1,.2),("D",IDX["D"],IDX["D"],"none",.2,.3)]
    assert positions(a,[(0.,.3)])==[1,2,3]
    assert positions(a,[])==[0,0,0]
    assert profile([(IDX["AE"],np.ones(3))]*40) is None
    raw,norm=vowel_features(np.ones((5,3)),None)
    assert raw.shape==(37,) and norm.shape==(15,) and np.isnan(norm).all()
    assert json.loads(json.dumps({k:int(v) for k,v in {"count":np.int64(2)}.items()}))=={"count":2}
    print("CONTEXT_SELFTEST_OK",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);selftest()
    data=collect(a.work)
    for k,j in TARGETS.items():run_direction(data,k,j)
if __name__=="__main__":main()
