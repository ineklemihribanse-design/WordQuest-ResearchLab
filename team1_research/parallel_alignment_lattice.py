"""Research-only local CTC path marginalization for sub/del/ins.
Automatic reference context and boundaries; not full utterance segmentation-free GOP.
All eligible gold events remain in denominators, even when inference abstains.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from learner_boundary_experts import acquire,parse,SPLIT,PHONES
from ctc_event_hard_negatives import get_model,canonical,ctc
from decisionlab_score_audit import choose,stats

def emit(tag,**data):print(tag,json.dumps(data,allow_nan=False),flush=True)

def ctc_batch(lp,seqs,blank):
    # Each candidate in this batch must have the same sequence length.
    seqs=np.asarray(seqs,dtype=int);assert seqs.ndim==2
    n,l=seqs.shape
    path=np.full((n,2*l+1),blank,dtype=int);path[:,1::2]=seqs
    allow=np.zeros_like(path,dtype=bool)
    if l:allow[:,2:]=(path[:,2:]!=blank)&(path[:,2:]!=path[:,:-2])
    prev=np.full(path.shape,-np.inf);prev[:,0]=0
    for row in lp:
        one=np.full_like(prev,-np.inf);one[:,1:]=prev[:,:-1]
        two=np.full_like(prev,-np.inf);two[:,2:]=prev[:,:-2];two[~allow]=-np.inf
        prev=np.logaddexp(np.logaddexp(prev,one),two)+row[path]
    return np.logaddexp(prev[:,-1],prev[:,-2]) if l else prev[:,0]

def selftest():
    lp=np.log(np.array([[.3,.5,.2],[.4,.2,.4],[.1,.7,.2],[.3,.4,.3]]))
    for seqs in (np.empty((1,0),int),np.array([[1],[2]]),np.array([[1,2],[1,1],[2,1]])):
        out=ctc_batch(lp,seqs,0)
        assert np.allclose(out,[ctc(lp,s.tolist(),0) for s in seqs])
    emit("LATTICE_SELFTEST",status="passed")

def feature(lp,centers,auto,i,kind,tid,blank):
    if kind=="ins":
        if not 0<i<len(auto):return None
        a,b=i-1,i;k=1
        focus=(auto[a][5]+auto[b][4])/2;fl,fh=focus-.045,focus+.045
    else:
        a=max(0,i-1);b=min(len(auto)-1,i+1);k=i-a
        fl,fh=auto[i][4:6]
    refids=[r[1] for r in auto[a:b+1]]
    lo,hi=auto[a][4],auto[b][5]
    if min(refids)<0 or not(0<=lo<hi and hi-lo<=2 and fl<fh):return None
    seq=tid[refids].tolist();expected=refids[k] if kind!="ins" else refids[k-1]
    candidates=np.array([-1] if kind=="del" else [j for j in range(39) if kind=="ins" or j!=expected])
    if kind=="del":seqs=[seq[:k]+seq[k+1:]]
    elif kind=="sub":seqs=[seq[:k]+[tid[j]]+seq[k+1:] for j in candidates]
    else:seqs=[seq[:k]+[tid[j]]+seq[k:] for j in candidates]
    f=np.flatnonzero((centers>=max(0,fl-.02))&(centers<=fh+.02))
    if not len(f):return None
    rank=np.argsort(-lp[f][:,tid].max(0));top=set(int(v) for v in rank if kind!="sub" or v!=expected)
    top3=set([int(v) for v in rank if kind!="sub" or v!=expected][:3])
    scores=[]
    for pad in (.015,.035,.060):
        ix=np.flatnonzero((centers>=max(0,lo-pad))&(centers<=hi+pad))
        if len(ix)<3:continue
        local=lp[ix];base=ctc(local,seq,blank)
        if not np.isfinite(base):continue
        s=ctc_batch(local,seqs,blank)
        if not np.isfinite(s).any():continue
        scores.append((s-base)/len(ix))
    if not scores:return None
    v=np.stack(scores);base=v[0]
    # Mean normalized log likelihood ratio across fixed boundary windows;
    # this is a robustness heuristic, not a full sequence probability.
    multi=np.mean(np.where(np.isfinite(v),v,-60),axis=0)
    out={}
    for arm,score,mask in (("top3",base,np.array([kind=="del" or j in top3 for j in candidates])),
                           ("all39",base,np.ones(len(candidates),bool)),
                           ("multiwindow",multi,np.ones(len(candidates),bool))):
        valid=mask&np.isfinite(score)
        if not valid.any():continue
        ids=np.flatnonzero(valid);j=ids[np.argmax(score[ids])]
        other=ids[ids!=j];margin=score[j]-np.max(score[other]) if len(other) else 0.
        alt=int(candidates[j])
        z=np.r_[np.clip(score[j],-60,60),np.clip(margin,0,60),
          np.exp(lp[f,blank]).mean(),np.log(max(fh-fl,.005)),len(f),len(scores),
          np.eye(39)[expected],np.eye(40)[alt+1]].astype("f")
        assert np.isfinite(z).all()
        out[arm]=(z,alt)
    return out

def collect(work,cap):
    ex,m,tid,blank,st,rf=get_model();rows={k:[] for k in ("sub","del","ins")};seen={};audit=collections.Counter()
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"))
        gold=parse(g.read_text(encoding="utf-8-sig"));matched=canonical(gold,auto)
        if matched is None or not auto:continue
        ref,gaps=matched;h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[h]=sp
        sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:continue
        x=x.astype("f")/32768
        if sr!=16000:x=resample_poly(x,16000,sr).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
        centers=(np.arange(len(lp))*st+(rf-1)/2)/16000
        for i,r in enumerate(ref):
            if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
            for kind in ("sub","del"):
                truth=r[3]==("substitution" if kind=="sub" else "deletion")
                y=r[2] if truth and kind=="sub" else -1
                z=feature(lp,centers,auto,i,kind,tid,blank)
                rows[kind].append((sp,truth,y,r[3]=="none",z))
        for i in range(1,len(ref)):
            gs=gaps[i]
            if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
            z=feature(lp,centers,auto,i,"ins",tid,blank)
            rows["ins"].append((sp,bool(gs),gs[0] if gs else -1,not gs,z))
        audit["used"]+=1
        if (n+1)%48==0:emit("LATTICE_PROGRESS",clips=n+1,counts={k:len(v) for k,v in rows.items()})
    emit("LATTICE_BANK",used=audit["used"],counts={k:len(v) for k,v in rows.items()})
    return rows

def train(kind,rows):
    S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool)
    Y=np.array([r[2] for r in rows]);clean=np.array([r[3] for r in rows],bool)
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert all(not set(S[a])&set(S[b]) for a,b in ((f,c),(f,d),(c,d)))
    for arm in ("top3","all39","multiwindow"):
        values=[r[4].get(arm) if r[4] else None for r in rows]
        valid=np.array([v is not None for v in values]);alt=np.array([v[1] if v else -2 for v in values])
        X=np.stack([v[0] if v else np.zeros(85,dtype="f") for v in values])
        exact=T&valid&((alt==Y) if kind!="del" else True)
        emit("LATTICE_SUPPORT",event=kind,arm=arm,events=[int(T[i].sum()) for i in (f,c,d)],candidate=[int(exact[i].sum()) for i in (f,c,d)],valid=[int(valid[i].sum()) for i in (f,c,d)])
        tr=f[valid[f]];h=np.r_[c,d];test=h[valid[h]]
        for task,label in (("exact",exact),("detected",T)):
            if not len(test) or len(np.unique(label[tr]))<2:
                emit("LATTICE_BLOCKED",event=kind,arm=arm,task=task,reason="insufficient fit labels");continue
            for model,m in (("lr",make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400))),
                              ("hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=5,random_state=762))):
                m.fit(X[tr],label[tr]);p=np.full(len(T),-np.inf);p[test]=m.predict_proba(X[test])[:,1]
                for far in (.002,.01):
                    gate,front=choose(p[c],label[c],T[c],clean[c],S[c],goal=.90,far=far)
                    emit("LATTICE_RESULT",event=kind,arm=arm,task=task,model=model,far=far,gate=gate[1] if gate else None,
                         dev=stats(p[d],label[d],T[d],clean[d],S[d],gate[0] if gate else np.inf),
                         frontier=stats(p[d],label[d],T[d],clean[d],S[d],front[0]) if front else None,release_approved=False)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);ap.add_argument("--cap",type=int,default=24);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    for k,rows in collect(a.work,a.cap).items():train(k,rows)
    emit("LATTICE_COMPLETE",scope="local CTC marginal paths, auto reference context, reused development",release_approved=False)
