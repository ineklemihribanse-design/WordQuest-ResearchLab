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
    rank=np.argsort(-lp[f][:,tid].max(0))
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
    multi[~np.isfinite(v).any(0)]=-np.inf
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


from sklearn.ensemble import HistGradientBoostingRegressor
from learner_boundary_experts import acoustic
from scipy.special import softmax
from sklearn.metrics import average_precision_score
def boundary_features(x,lp,centers,auto,i,tid,blank):
    r=auto[i];lo,hi=r[4:6];e=r[1]
    if e<0 or not 0<=lo<hi<=len(x)/16000 or hi-lo<.02:return None
    a=np.flatnonzero((centers>=max(0,lo-.08))&(centers<=hi+.08))
    if len(a)<3:return None
    q=np.exp(lp[a,tid[e]]);z=q/max(q.sum(),1e-10)
    cdf=np.cumsum(z);times=centers[a]
    qs=np.interp([.1,.25,.5,.75,.9],cdf,times)
    # Acoustic features in fixed surrounding windows, no human boundary input.
    out=np.r_[hi-lo,qs-lo,qs-hi,q.max(),q.mean(),np.exp(lp[a,blank]).mean(),
              acoustic(x,max(0,lo-.035),min(len(x)/16000,lo+.035)),
              acoustic(x,max(0,hi-.035),min(len(x)/16000,hi+.035)),np.eye(39)[e]]
    return out.astype("f") if np.isfinite(out).all() else None
def extra_evidence(lp,centers,auto,i,kind,tid,blank):
    # Same reference and competing event hypotheses in shifted local windows.
    if kind=="ins":
        if not 0<i<len(auto):return None
        a,b=i-1,i;k=1;pivot=(auto[a][5]+auto[b][4])/2
        fl,fh=pivot-.035,pivot+.035
    else:
        a=max(0,i-1);b=min(len(auto)-1,i+1);k=i-a;fl,fh=auto[i][4:6]
    ref=[r[1] for r in auto[a:b+1]]
    if min(ref)<0:return None
    lo,hi=auto[a][4],auto[b][5]
    if not 0<=lo<hi or hi-lo>2:return None
    seq=tid[ref].tolist()
    cand=np.array([-1] if kind=="del" else list(range(39)))
    altseq=[seq[:k]+seq[k+1:]] if kind=="del" else [seq[:k]+[tid[j]]+seq[k:] for j in cand]
    # Compare against other event family, not merely canonical.
    rivals=([seq[:k]+[tid[j]]+seq[k+1:] for j in range(39) if tid[j]!=seq[k]]
            if kind=="del" else [seq[:j]+[tid[v]]+seq[j+1:] for j in range(len(seq)) for v in range(39) if tid[v]!=seq[j]])
    if not rivals:return None
    evidence=[];competitors=[]
    for left,right in ((.015,.015),(.045,.015),(.015,.045),(.045,.045),(.075,.075)):
        ix=np.flatnonzero((centers>=max(0,lo-left))&(centers<=hi+right))
        if len(ix)<3:continue
        z=lp[ix];base=ctc(z,seq,blank)
        if not np.isfinite(base):continue
        alt=ctc_batch(z,altseq,blank);r=ctc_batch(z,rivals,blank)
        if not np.isfinite(alt).any():continue
        evidence.append(np.clip((alt-base)/len(ix),-60,60))
        competitors.append(np.clip((np.max(r)-base)/len(ix),-60,60))
    if not evidence:return None
    mat=np.stack(evidence);avg=np.mean(mat,axis=0);j=int(avg.argmax());v=mat[:,j]
    rank=np.sort(avg);other=rank[-2] if len(rank)>1 else rank[-1]
    focus=np.flatnonzero((centers>=max(0,fl-.02))&(centers<=fh+.02))
    if not len(focus):return None
    z=np.r_[v.mean(),v.min(),v.max(),v.std(),avg[j]-other,
        np.mean(v-np.array(competitors)),np.min(v-np.array(competitors)),
        np.mean(mat.argmax(1)==j),np.exp(lp[focus,blank]).mean(),
        np.log(max(fh-fl,.005)),len(focus),len(v),
        np.eye(39)[ref[min(k,len(ref)-1)]],np.eye(40)[cand[j]+1]].astype("f")
    return (z,int(cand[j])) if np.isfinite(z).all() else None
def collect_v2(work,cap,kind):
    ex,m,tid,blank,st,rf=get_model();rows=[];seen={};audit=collections.Counter()
    for n,(g,a,w,sp) in enumerate(acquire(work,cap)):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"))
        matched=canonical(gold,auto)
        if matched is None or not auto:audit["unmatched"]+=1;continue
        ref,gaps=matched;h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[h]=sp
        sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:continue
        x=x.astype("f")/32768
        if sr!=16000:
            from math import gcd
            d=gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
        if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
        with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
        centers=(np.arange(len(lp))*st+(rf-1)/2)/16000
        if kind=="boundary":
            for i,r in enumerate(ref):
                if r[3] not in ("none","substitution") or not 0<=r[4]<r[5]<=len(x)/16000+.001:continue
                z=boundary_features(x,lp,centers,auto,i,tid,blank)
                if z is None:audit["no_feature"]+=1;continue
                lo,hi=auto[i][4:6]
                rows.append((sp,z,np.array(r[4:6])-np.array([lo,hi]),lo,hi))
        else:
            for i in (range(len(ref)) if kind=="del" else range(1,len(ref))):
                if kind=="del":
                    r=ref[i]
                    if r[1]<0 or r[3] not in ("none","substitution","deletion"):continue
                    truth=r[3]=="deletion";y=-1;clean=r[3]=="none"
                else:
                    gs=gaps[i]
                    if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                    truth=bool(gs);y=gs[0] if gs else -1;clean=not gs
                old=feature(lp,centers,auto,i,kind,tid,blank)
                new=extra_evidence(lp,centers,auto,i,kind,tid,blank)
                rows.append((sp,truth,y,clean,old.get("multiwindow") if old else None,new))
        audit["used"]+=1
        if (n+1)%48==0:emit("SPECIALIST_PROGRESS",kind=kind,clips=n+1,rows=len(rows))
    emit("SPECIALIST_BANK",kind=kind,counts=dict(audit),rows=len(rows))
    return rows
def boundary_train(rows):
    S=np.array([r[0] for r in rows]);X=np.stack([r[1] for r in rows]);Y=np.stack([r[2] for r in rows])
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert min(map(len,(f,c,d)))>50
    assert all(not set(S[a])&set(S[b]) for a,b in ((f,c),(f,d),(c,d)))
    lo=np.array([r[3] for r in rows]);hi=np.array([r[4] for r in rows])
    def metric(pred,ix):
        # Reject invalid boundary proposals; retain original bounds.
        v=pred.copy();valid=(lo[ix]+v[:,0]>=0)&(hi[ix]+v[:,1]>lo[ix]+v[:,0]+.005)
        v[~valid]=0
        e=abs(v-Y[ix])*1000
        return dict(n=len(ix),median_ms=np.median(e,axis=0).tolist(),p90_ms=np.quantile(e,.9,axis=0).tolist(),within20=float((e<=20).mean()),within40=float((e<=40).mean()),rejected=int((~valid).sum()))
    results=[]
    for name,models in [("unchanged",None),("hgb_offsets",[HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=24,l2_regularization=5,loss="absolute_error",random_state=762) for _ in range(2)])]:
        if models:
            for j,m in enumerate(models):m.fit(X[f],Y[f,j].clip(-.15,.15))
        def pred(ix):return np.stack([m.predict(X[ix]) for m in models],1).clip(-.15,.15) if models else np.zeros((len(ix),2))
        for scale in ((.5,1.) if models else (0.,)):
            results.append(dict(model=name,scale=scale,cal=metric(pred(c)*scale,c),dev=metric(pred(d)*scale,d)))
    emit("BOUNDARY_TERMINAL",comparisons=results,speakers={k:len(set(S[ix])) for k,ix in zip(("fit","cal","dev"),(f,c,d))},scope="annotated L2-ARCTIC correct/substituted phone spans; no independent test; research only",release_approved=False)
def event_train(kind,rows):
    S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool);Y=np.array([r[2] for r in rows]);clean=np.array([r[3] for r in rows],bool)
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert all(not set(S[a])&set(S[b]) for a,b in ((f,c),(f,d),(c,d)))
    emit("EVENT_SUPPORT",kind=kind,events=[int(T[ix].sum()) for ix in (f,c,d)],clean=[int(clean[ix].sum()) for ix in (f,c,d)],speakers=[len(set(S[ix])) for ix in (f,c,d)])
    results=[]
    for col,name,size in ((4,"existing_multiwindow",85),(5,"competing_event_shifted",91)):
        values=[r[col] for r in rows];valid=np.array([v is not None for v in values]);alt=np.array([v[1] if v else -2 for v in values]);X=np.stack([v[0] if v else np.zeros(size,dtype="f") for v in values])
        exact=T&valid&((alt==Y) if kind!="del" else True)
        tr=f[valid[f]];test=np.r_[c,d];test=test[valid[test]]
        if len(tr)==0 or len(np.unique(exact[tr]))<2 or not len(test):
            emit("EVENT_BLOCKED",kind=kind,arm=name);continue
        for task,label in (("detected",T),("exact",exact)):
            if len(np.unique(label[tr]))<2:continue
            for model,m in (("lr",make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400,class_weight="balanced"))),("hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=16,l2_regularization=5,class_weight="balanced",random_state=762))):
                m.fit(X[tr],label[tr]);p=np.full(len(T),-np.inf);p[test]=m.predict_proba(X[test])[:,1]
                for far in (.002,.01):
                    gate,front=choose(p[c],label[c],T[c],clean[c],S[c],goal=.95,far=far)
                    item=dict(kind=kind,arm=name,task=task,model=model,far=far,gate=gate[1] if gate else None,
                         dev=stats(p[d],label[d],T[d],clean[d],S[d],gate[0] if gate else np.inf),
                         frontier_cal=front[1] if front else None,frontier_dev=stats(p[d],label[d],T[d],clean[d],S[d],front[0]) if front else None,release_approved=False)
                    results.append(item);emit("EVENT_RESULT",**item)
    emit("EVENT_TERMINAL",kind=kind,comparisons=len(results),scope="natural human annotations; internal gaps with <=1 annotated insertion; L2-ARCTIC CC BY-NC research only, reused development, no weights",release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);ap.add_argument("--cap",type=int,default=24);ap.add_argument("--kind",choices=("boundary","del","ins"),required=True);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    rows=collect_v2(a.work,a.cap,a.kind);assert rows
    if a.kind=="boundary":boundary_train(rows)
    else:event_train(a.kind,rows)
