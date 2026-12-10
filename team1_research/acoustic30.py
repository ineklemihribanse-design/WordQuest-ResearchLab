"""Thirty controlled Team1 research arms. Real held speakers; synthetic fit only."""
import argparse,collections,hashlib,json,math,tempfile
from pathlib import Path
import numpy as np
import parselmouth
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,acoustic
from full_l2_target_experts import tree,sha_file
PAIRS=[("IH","IY","v"),("AE","EH","v"),("TH","T","sf"),("DH","D","sf"),("D","T","s"),("V","W","vf"),("S","SH","f"),("R","L","vf"),("F","TH","f"),("UH","UW","v")]
ARMS=["baseline","targeted","targeted_synthetic"]
TARGETS={IDX[p] for a,b,_ in PAIRS for p in (a,b)}
GROUPS=[set(s.split()) for s in ["AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW","P B T D K G","F V TH DH S Z SH ZH HH","CH JH","M N NG","R L W Y"]]
def group(p):
    return next((i for i,g in enumerate(GROUPS) if p>=0 and PHONES[p] in g),-1)
def emit(tag,**kw): print(tag,json.dumps(kw,allow_nan=False),flush=True)
def stable(x): return hashlib.sha256(str(x).encode()).digest()
def window(x,lo,hi):
    a,b=round(lo*16000),round(hi*16000)
    if not(0<=a<b<=len(x) and 320<=b-a<=12000):return None
    l=max(0,a-960);h=min(len(x),b+960)
    return x[l:h].copy(),a-l,b-l
def frame(x,c):
    i=int(round(c));a=np.zeros(400);l=max(0,i-200);h=min(len(x),i+200)
    if h>l:a[l-i+200:h-i+200]=x[l:h]
    return a
def features(z):
    x,a,b=z;lo,hi=a/16000,b/16000
    base=acoustic(x,lo,hi)
    snd=parselmouth.Sound(x,sampling_frequency=16000)
    p=snd.to_pitch(time_step=.01,pitch_floor=65,pitch_ceiling=500)
    fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
    ff=[];vo=[]
    for t in np.linspace(lo+.1*(hi-lo),hi-.1*(hi-lo),5):
        hz=p.get_value_at_time(float(t));v=np.array([fm.get_value_at_time(i,float(t)) for i in (1,2,3)])
        voiced=np.isfinite(hz) and 65<=hz<=500;vo.append(float(voiced))
        ff.append(np.log(v) if voiced and np.isfinite(v).all() and 100<v[0]<v[1]<v[2]<5500 else [np.nan]*3)
    ff=np.array(ff);v=np.r_[ff.ravel(),ff[-1]-ff[0],vo,np.log(hi-lo)]
    centers=np.r_[a-480,a-240,a,a+(b-a)*np.array([.15,.35,.55,.75,.95]),b+240,b+480]
    spec=[]
    for c in centers:
        q=frame(x,c);power=abs(np.fft.rfft(q*np.hanning(400),512))**2;freq=np.fft.rfftfreq(512,1/16000)
        total=max(power[1:].sum(),1e-12);mu=(power[1:]*freq[1:]).sum()/total
        ac=np.fft.irfft(power,512);per=max(0.,np.max(ac[32:246])/max(ac[0],1e-12))
        ratios=[np.log((power[(freq>=l)&(freq<h)].sum()+1e-9)/(total+1e-9)) for l,h in [(0,500),(500,2000),(2000,4000),(4000,8001)]]
        spec.append([np.log(np.mean(q*q)+1e-9),per,np.mean(np.signbit(q[1:])!=np.signbit(q[:-1])),mu/8000,*ratios])
    s=np.array(spec);s[:,0]-=np.median(s[:,0]);rise=np.diff(s[:,0]);r=int(rise.argmax())
    on=np.flatnonzero((s[:,1]>=.4)&(np.arange(len(s))>=r));lag=(centers[on[0]]-centers[r])/16000 if len(on) else np.nan
    stop=np.r_[s[:,:3].ravel(),rise,lag];fric=np.r_[s[:,2:].ravel(),np.diff(s[:,3]),np.diff(s[:,-1])]
    out=np.r_[base,v,stop,fric].astype("f")
    assert out.shape==(193,),out.shape
    return out
# 51 base, 24 vowel, 40 stop, 78 frication. VOT is a timing proxy, not human VOT gold.
def columns(kind):
    d={"v":np.arange(51,75),"s":np.arange(75,115),"f":np.arange(115,193)}
    return np.r_[np.arange(51),*[d[k] for k in kind]]
def splice(target,donor):
    x,a,b=target;y,c,d=donor;n=b-a;m=d-c
    if not .9<=m/n<=1.1:return None
    q=np.interp(np.linspace(0,m-1,n),np.arange(m),y[c:d]);v=x[a:b]
    u,r=np.sqrt(np.mean(v*v)),np.sqrt(np.mean(q*q))
    if min(u,r)<.001 or not .5<=u/r<=2:return None
    q*=u/r;fade=min(80,n//6);w=np.ones(n);w[:fade]=np.linspace(0,1,fade);w[-fade:]=np.linspace(1,0,fade)
    out=x.copy();out[a:b]=v*(1-w)+q*w
    return (out,a,b) if np.max(abs(out))<1 else None
def donor(rec,p,bank):
    h,ctx,z=rec;n=z[2]-z[1]
    cand=[r for r in bank[p] if r[0]!=h and any(u>=0 and u==v for u,v in zip(ctx,r[1])) and .9<=(r[2][2]-r[2][1])/n<=1.1]
    cand.sort(key=lambda r:(-sum(u>=0 and u==v for u,v in zip(ctx,r[1])),abs((r[2][2]-r[2][1])-n),stable(r[0])))
    for r in cand[:20]:
        q=splice(z,r[2])
        if q is not None:return q
    return None
def collect(work):
    X=[];E=[];Y=[];S=[];syn=collections.defaultdict(list);seen={};audit=collections.Counter();bounds=[]
    for sp,clips in tree(work):
        pool=collections.defaultdict(list)
        for g,a,w in sorted(clips,key=lambda t:stable(t[0].name)):
            audit["clips"]+=1;h=sha_file(w)
            if h in seen:
                assert seen[h]==sp;continue
            seen[h]=sp
            raw=parse(g.read_text(encoding="utf-8-sig"));audit.update("label_"+r[3] for r in raw)
            gold=[r for r in raw if r[3]!="insertion"];auto=parse(a.read_text(encoding="utf-8-sig"))
            if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:audit["sequence_mismatch"]+=1;continue
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
            x=x.astype("f")/32768.
            if sr!=16000:
                q=math.gcd(sr,16000);x=resample_poly(x,16000//q,sr//q).astype("f")
            if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
            for i,(r,t) in enumerate(zip(gold,auto)):
                _,e,y,k,lo,hi=r;al,ah=t[4:]
                if e not in TARGETS or y<0 or k not in ("none","substitution"):continue
                z=window(x,al,ah)
                if z is None or window(x,lo,hi) is None:audit["bad_bounds"]+=1;continue
                f=features(z);assert np.isfinite(f[:51]).all()
                X.append(f);E.append(e);Y.append(y);S.append(sp)
                if SPLIT[sp]=="dev":bounds.append([abs(lo-al)*1000,abs(hi-ah)*1000])
                if SPLIT[sp]=="fit" and e==y and max(abs(lo-al),abs(hi-ah))<=.015 and len(pool[e])<150:
                    ctx=(group(gold[i-1][2]) if i else -1,group(gold[i+1][2]) if i+1<len(gold) else -1)
                    pool[e].append((h,ctx,z))
        if SPLIT[sp]=="fit":
            for a,b,_ in PAIRS:
                for src,dst in [(a,b),(b,a)]:
                    e,y=IDX[src],IDX[dst];n=0
                    for r in pool[e]:
                        if n>=30:break
                        wrong=donor(r,y,pool);sham=donor(r,e,pool)
                        if wrong is None or sham is None:continue
                        syn[e,y].extend([(features(wrong),1),(features(sham),0)]);n+=1
                    audit["synthetic_pairs"]+=n
        emit("ACOUSTIC30_PROGRESS",groups=len(set(S)),positions=len(E),synthetic_pairs=audit["synthetic_pairs"])
    X,E,Y,S=map(np.asarray,(X,E,Y,S));parts=np.array([SPLIT[s] for s in S])
    assert len(set(S))==24 and X.shape==(len(E),193)
    emit("ACOUSTIC30_BANK",audit=dict(audit),positions=len(E),median_dev_boundary_ms=np.median(bounds,axis=0).tolist(),scope="real matched substitutions only; unknown and unmatched counts retained")
    return X,E,Y,S,parts,syn
def metrics(p,y,clean,s,t):
    a=p>=t;tp=int((a&y).sum());fp=int(a.sum())-tp
    return dict(tp=tp,fp=fp,fn=int(y.sum())-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/max(1,y.sum()),clean_far=float((a&clean).sum()/max(1,clean.sum())),true_speakers=len(set(s[a&y])))
def thresholds(p,y,clean,s):
    order=np.argsort(-p,kind="stable");ends=np.r_[np.flatnonzero(np.diff(p[order])!=0),len(p)-1]
    tp=np.cumsum(y[order])[ends];n=ends+1;prec=tp/n;far=np.cumsum(clean[order])[ends]/max(1,clean.sum());z=1.96
    lower=(prec+z*z/(2*n)-z*np.sqrt(prec*(1-prec)/n+z*z/(4*n*n)))/(1+z*z/n)
    front=[j for j in range(len(ends)) if far[j]<=.002 and tp[j]>0]
    strict=[j for j in front if prec[j]>=.95 and n[j]>=20 and lower[j]>=.8]
    best=None
    for j in sorted(strict,key=lambda j:-tp[j]):
        t=float(p[order[ends[j]]])
        if metrics(p,y,clean,s,t)["true_speakers"]>=3:best=t;break
    f=float(p[order[ends[max(front,key=lambda j:(tp[j],prec[j]) )]]]) if front else None
    return best,f
def run(num,pair,arm,bank):
    X,E,Y,S,P,syn=bank;a,b,kind=pair;out=[]
    for src,dst in [(a,b),(b,a)]:
        k,j=IDX[src],IDX[dst];f,c,d=[np.flatnonzero((P==s)&(E==k)) for s in ("fit","cal","dev")];y=Y==j;clean=Y==E
        support=[dict(target=int(y[i].sum()),clean=int(clean[i].sum()),other=int((~y[i]&~clean[i]).sum()),speakers=len(set(S[i][y[i]]))) for i in (f,c,d)]
        r=dict(direction=[src,dst],support=support)
        if support[0]["target"]<5 or support[0]["speakers"]<2 or support[0]["clean"]<30 or min(support[1]["target"],support[2]["target"])<1:
            out.append(dict(r,status="insufficient_real_support"));continue
        col=np.arange(51) if arm=="baseline" else columns(kind)
        z=X[f][:,col];yy=y[f].astype(int);w=np.where(yy==1,min(8.,float((yy==0).sum()/yy.sum())),1.);added=0
        if arm=="targeted_synthetic":
            q=syn[k,j]
            if len(q)<20:out.append(dict(r,status="insufficient_synthetic_controls",synthetic_rows=len(q)));continue
            sy=np.array([v[1] for v in q]);assert sy.sum()*2==len(sy)
            z=np.r_[z,np.stack([v[0] for v in q])[:,col]];yy=np.r_[yy,sy];w=np.r_[w,np.full(len(sy),.35)];added=len(sy)
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,l2_regularization=5,random_state=762).fit(z,yy,sample_weight=w)
        cp=m.predict_proba(X[c][:,col])[:,1];dp=m.predict_proba(X[d][:,col])[:,1]
        t,ft=thresholds(cp,y[c],clean[c],S[c]);metric=lambda v:metrics(dp,y[d],clean[d],S[d],v)
        out.append(dict(r,status="completed",synthetic_rows=added,ap=float(average_precision_score(y[d],dp)),threshold=t,dev=metric(t if t is not None else np.inf),frontier_cal=metrics(cp,y[c],clean[c],S[c],ft) if ft is not None else None,frontier_dev=metric(ft) if ft is not None else None))
    emit("ACOUSTIC30_RESULT",experiment=num,pair=list(pair[:2]),arm=arm,results=out,release_approved=False)
    return any(x["status"]=="completed" for x in out)
def selftest():
    x=(.1*np.sin(np.arange(4000)*2*np.pi*170/16000)).astype("f");z=(x,1200,2800)
    assert features(z).shape==(193,)
    q=splice(z,z);assert q is not None and np.max(abs(q[0]-x))<1e-6
    assert len(PAIRS)*len(ARMS)==30
    assert thresholds(np.array([.9,.8,.7]),np.array([1,0,1],bool),np.array([0,1,0],bool),np.array(["a","b","c"]))==(None,.9)
    emit("ACOUSTIC30_SELFTEST",status="passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");a=p.parse_args();selftest()
    if not a.selftest:
        with tempfile.TemporaryDirectory(prefix="acoustic30-") as tmp:
            bank=collect(Path(tmp));complete=blocked=failed=0
            for i,pair in enumerate(PAIRS):
                for j,arm in enumerate(ARMS):
                    n=3*i+j+1
                    try:
                        if run(n,pair,arm,bank):complete+=1
                        else:blocked+=1
                    except Exception as e:
                        emit("ACOUSTIC30_FAILED",experiment=n,error_type=type(e).__name__);failed+=1
            emit("ACOUSTIC30_TERMINAL",scheduled=30,completed=complete,blocked=blocked,failed=failed,release_approved=False)
            assert complete+blocked+failed==30 and failed==0 and complete>0
