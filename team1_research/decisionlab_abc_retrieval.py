"""Paired A/B/C evidence, independent Wav2Vec2 retrieval and speaker-crossfit fusion.
L2-ARCTIC NC and OpenPronounce AGPL research only; no weights/rows exported.
A/C encoder frozen, B independent acoustic features. FAISS exact cosine search,
not a reproduction of published PER-MDD. Reused development speakers.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np,torch,parselmouth,faiss
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import softmax
from huggingface_hub import HfApi
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,acquire
from physical_multiscale import all_features
from independent_c_prototypes import load
from decisionlab_score_audit import DIRECTIONS,report
TARGETS={IDX[a]:IDX[b] for a,b in DIRECTIONS}
def emit(tag,**x):print(tag,json.dumps(x,allow_nan=False),flush=True)
def collect(work,cap):
    repo="OpenPronounce/wav2vec2-base-phones-en";info=HfApi(token=False).model_info(repo)
    assert info.sha and info.card_data and info.card_data.to_dict().get("license") in ("agpl-3.0","agpl-3.0-or-later")
    emit("ABC_SOURCE",C_revision=info.sha,C_license="AGPL-3.0 research only",A_revision="132c3327b3150dc081f14035e1d31adb6db5074a")
    models=[load("Peacockery/hubert-base-phoneme-en","132c3327b3150dc081f14035e1d31adb6db5074a"),load(repo,info.sha)]
    rows=[];seen={};audit=collections.Counter()
    for i,(g,a,w,sp) in enumerate(acquire(work,cap)):
        audit["clips_scanned"]+=1
        gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"];auto=parse(a.read_text(encoding="utf-8-sig"))
        if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:audit["mismatch"]+=1;continue
        digest=hashlib.sha256(w.read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[digest]=sp
        sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:continue
        x=x.astype("f")/32768.
        if sr!=16000:x=resample_poly(x,16000,sr)
        dur=len(x)/16000
        if not .5<=dur<=15 or not np.isfinite(x).all():continue
        ids=[j for j,(r,t) in enumerate(zip(gold,auto)) if r[1] in TARGETS and r[2]>=0 and r[3] in ("none","substitution") and 0<=t[4]<t[5]<=dur+.0001 and t[5]-t[4]>=.02]
        if not ids:continue
        snd=parselmouth.Sound(x,sampling_frequency=16000)
        pitch=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
        fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
        banks=[]
        for ex,m,st,rc in models:
            with torch.inference_mode():o=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
            mid=o.hidden_states[len(o.hidden_states)//2][0].numpy()
            last=o.hidden_states[-1][0].numpy()
            centers=(np.arange(len(mid))*st+(rc-1)/2)/16000
            banks.append((centers,mid,last))
        for j in ids:
            e,y=gold[j][1:3];lo,hi=auto[j][4:6];hi=min(hi,dur)
            b=all_features(x,lo,hi,pitch,fm)
            def idx(centers,l,h):
                ii=np.flatnonzero((centers>=l)&(centers<h))
                return ii if len(ii) else np.array([np.argmin(abs(centers-(l+h)/2))])
            ca,ma,la=banks[0];ii=idx(ca,lo,hi);a=np.r_[ma[ii].mean(0),la[ii].mean(0)]
            cc,mc,lc=banks[1];ii=idx(cc,lo,hi);center=int(np.argmin(abs(cc-(lo+hi)/2)))
            cmean=mc[ii].mean(0);cmid=mc[center];ctri=np.concatenate([mc[idx(cc,lo+(hi-lo)*k/3,lo+(hi-lo)*(k+1)/3)].mean(0) for k in range(3)])
            rows.append((e,y,sp,a,b,cmean,cmid,ctri))
        audit["used_clips"]+=1
        if (i+1)%48==0:emit("ABC_PROGRESS",clips=i+1,rows=len(rows))
    assert rows
    z={k:np.array([r[j] for r in rows]) if j<3 else np.stack([r[j] for r in rows]).astype("f") for j,k in enumerate(("E","Y","S","A","B","Cmean","Cmid","Ctri"))}
    emit("ABC_BANK",audit=dict(audit),rows=len(rows),speakers=len(set(z["S"])))
    return z
def lr():
    return make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True),StandardScaler(),LogisticRegression(C=.1,max_iter=400))
def direct(X,y,f,t):
    m=lr().fit(X[f],y[f]);out=np.zeros((len(t),3));out[:,m.classes_]=m.predict_proba(X[t]);return out
def retrieve(X,y,f,t):
    # Exact cosine, fit-only center/scales, class-specific neighbors.
    sc=StandardScaler().fit(X[f]);a=np.ascontiguousarray(normalize(sc.transform(X[f]).clip(-10,10)),dtype="f")
    b=np.ascontiguousarray(normalize(sc.transform(X[t]).clip(-10,10)),dtype="f")
    values=[];protos=[]
    for k in range(3):
        z=np.ascontiguousarray(a[y[f]==k]);assert len(z)>=3
        index=faiss.IndexFlatIP(z.shape[1]);index.add(z)
        q,_=index.search(b,min(7,len(z)))
        values.extend([q[:,0],q.mean(1)])
        proto=normalize(z.mean(0,keepdims=True))[0];protos.append(b@proto)
    v=np.stack(values+protos,axis=1)
    # Fixed diagnostic score for raw nearest neighbors, not calibrated.
    p=softmax(12*v[:,1:6:2],axis=1)
    return np.c_[p,v]
def direction(z,k,j):
    mask=z["E"]==k;E,Y,S,A,B,Cmean,Cmid,Ctri=[z[n][mask] for n in ("E","Y","S","A","B","Cmean","Cmid","Ctri")]
    y=np.where(Y==k,0,np.where(Y==j,1,2));part=np.array([SPLIT[s] for s in S])
    f,c,d=[np.flatnonzero(part==n) for n in ("fit","cal","dev")]
    emit("ABC_SUPPORT",direction=PHONES[k]+"->"+PHONES[j],counts=[[int((y[i]==v).sum()) for v in range(3)] for i in (f,c,d)],speakers=[len(set(S[i])) for i in (f,c,d)])
    if not len(c) or not len(d) or min(np.bincount(y[f],minlength=3))<9 or min((y[i]==1).sum() for i in (c,d))<3:
        emit("ABC_BLOCKED",direction=PHONES[k]+"->"+PHONES[j],reason="insufficient support");return
    t=np.r_[c,d];features=[(A,direct),(B,direct),(Cmean,retrieve),(Cmid,retrieve),(Ctri,retrieve)]
    folds=list(GroupKFold(3).split(f,groups=S[f]))
    if any(min(np.bincount(y[f[tr]],minlength=3))<3 for tr,va in folds):
        emit("ABC_BLOCKED",direction=PHONES[k]+"->"+PHONES[j],reason="insufficient grouped fit support");return
    oof=[];held=[]
    for X,fn in features:
        p=fn(X,y,f,t);v=np.empty((len(f),p.shape[1]));cover=np.zeros(len(f),int)
        for tr,va in folds:
            assert not set(S[f[tr]])&set(S[f[va]])
            v[va]=fn(X,y,f[tr],f[va]);cover[va]+=1
        assert (cover==1).all()
        oof.append(v);held.append(p)
    def output(name,s):
        score=np.full(len(E),-np.inf);score[t]=s
        report(name,score,np.full(len(E),j),E,Y,S,c,d,"ABC_paired",(k,j))
    for name,p in zip(("A","B","C_mean_raw","C_center_raw","C_three_raw"),held):output(name,p[:,1])
    for name,ix in (("C_learned",[2,3,4]),("AB_crossfit",[0,1]),("ABC_crossfit",[0,1,2,3,4])):
        m=lr().fit(np.hstack([oof[i] for i in ix]),y[f]);p=m.predict_proba(np.hstack([held[i] for i in ix]))
        output(name,p[:,list(m.classes_).index(1)])
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,l2_regularization=5,random_state=762).fit(np.hstack(oof),y[f])
    output("ABC_crossfit_hgb",m.predict_proba(np.hstack(held))[:,list(m.classes_).index(1)])
    # Diagnostic correlation of held target error decisions, same cohort.
    errors=[(p[len(c):,:3].argmax(1)!=y[d]).astype(float) for p in held]
    for i in (0,1):
        r=np.corrcoef(errors[i],errors[3])[0,1] if errors[i].std() and errors[3].std() else None
        emit("ABC_DEPENDENCE",direction=PHONES[k]+"->"+PHONES[j],pair=["A/C","B/C"][i],correlation=float(r) if r is not None else None)
def selftest():
    x=np.array([[1.,0],[.9,.1],[.8,.2],[-1.,0],[-.9,.1],[-.8,.2],[0.,1],[.1,.9],[.2,.8]],dtype="f")
    y=np.repeat(np.arange(3),3);p=retrieve(x,y,np.arange(9),np.array([0,3,6]))
    assert p.shape==(3,12) and np.isfinite(p).all() and np.allclose(p[:,:3].sum(1),1)
    emit("ABC_SELFTEST",status="passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=36);a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);faiss.omp_set_num_threads(1);selftest()
    z=collect(a.work,a.cap)
    for k,j in TARGETS.items():direction(z,k,j)
    emit("ABC_COMPLETE",scope="matched research-only cohort, independent encoder not independent final test",release_approved=False)
