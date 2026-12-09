"""Exhaustive vectorized local CTC edit candidates + fit-only supervised reranking.
L2-ARCTIC noncommercial research. Internal gaps, unambiguous single insertions.
No raw/per-record data or weights exported; development speakers reused.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
from learner_boundary_experts import PHONES,SPLIT,parse
from full_l2_target_experts import tree,sha_file
from ctc_event_hard_negatives import get_model,canonical,ctc,select,metrics

def sums(lp,seqs,blank):
    seqs=np.asarray(seqs,dtype=int);assert seqs.ndim==2
    n,l=seqs.shape;path=np.full((n,2*l+1),blank,dtype=int);path[:,1::2]=seqs
    p=np.full(path.shape,-np.inf);p[:,0]=0
    allow=np.zeros(path.shape,bool)
    if l:allow[:,2:]=(path[:,2:]!=blank)&(path[:,2:]!=path[:,:-2])
    for row in lp:
        one=np.full_like(p,-np.inf);one[:,1:]=p[:,:-1]
        two=np.full_like(p,-np.inf);two[:,2:]=p[:,:-2];two[~allow]=-np.inf
        p=np.logaddexp(np.logaddexp(p,one),two)+row[path]
    return np.logaddexp(p[:,-1],p[:,-2]) if l else p[:,0]
def selftest():
    rng=np.random.default_rng(762)
    lp=np.log(rng.dirichlet(np.ones(5),size=9))
    for seq in [np.empty((2,0),int),np.array([[1],[2]]),np.array([[1,1],[1,2],[3,4]])]:
        assert np.allclose(sums(lp,seq,0),[ctc(lp,list(s),0) for s in seq],atol=1e-9)
    print("VECTOR_CTC_TEST: OK",flush=True)

def extract(lp,centers,auto,tid,blank,i,kind):
    n=len(auto)
    if kind=="ins":
        if not 0<i<n:return None
        left=i-1;right=i;k=1
        a=(auto[left][5]+auto[right][4])/2-.045;b=a+.09
        expected=auto[left][1]
    else:
        left=max(0,i-1);right=min(n-1,i+1);k=i-left
        a,b=auto[i][4:6];expected=auto[i][1]
    e=[z[1] for z in auto[left:right+1]]
    l=auto[left][4];r=auto[right][5]
    if not(0<=l<r and b>a and r-l<=2.):return None
    ref=tid[e].tolist();cand=np.arange(39)
    if kind=="sub":
        cand=cand[cand!=expected];seq=[ref[:k]+[tid[p]]+ref[k+1:] for p in cand]
    elif kind=="ins":seq=[ref[:k]+[tid[p]]+ref[k:] for p in cand]
    else:cand=np.array([-1]);seq=[ref[:k]+ref[k+1:]]
    ix=np.flatnonzero((centers>=max(0,l-.015))&(centers<=r+.015))
    wide=np.flatnonzero((centers>=max(0,l-.055))&(centers<=r+.055))
    focus=np.flatnonzero((centers>=max(0,a-.025))&(centers<=b+.025))
    if min(len(ix),len(wide))<3 or not len(focus):return None
    z=[]
    for inds in (ix,wide):
        refscore=ctc(lp[inds],ref,blank)
        if not np.isfinite(refscore):return None
        scores=sums(lp[inds],seq,blank)
        z.append(np.clip(scores-refscore,-100,100))
    if not np.isfinite(z[0]).any():return None
    z=[np.nan_to_num(s,nan=-100,neginf=-100,posinf=100) for s in z]
    q=lp[focus][:,tid];ranks=np.argsort(np.argsort(-z[0]));qmax=q.max(0);qmean=q.mean(0)
    old=np.argsort(-qmax)
    old=old[old!=expected][:3] if kind=="sub" else old[:3]
    old_ix=np.flatnonzero(np.isin(cand,old)) if kind!="del" else np.array([0])
    old_best=int(cand[old_ix[np.argmax(z[0][old_ix])]]) if len(old_ix) else -2
    all_best=int(cand[np.argmax(z[0])])
    # Top candidates by both windows plus the previous acoustic shortlist.
    inds=np.unique(np.r_[np.argsort(-z[0])[:6],np.argsort(-z[1])[:6],old_ix])
    qmax=np.r_[qmax,float(lp[focus,blank].max())];qmean=np.r_[qmean,float(lp[focus,blank].mean())]
    f=[]
    for j in inds:
        p=cand[j];f.append(np.r_[z[0][j],z[1][j],z[0][j]/len(ix),z[1][j]/len(wide),z[0][j]-z[0].max(),z[1][j]-z[1].max(),ranks[j],qmax[p],qmean[p],qmax[expected],qmean[expected],len(focus),np.log(max(b-a,.005)),np.exp(lp[focus,blank]).mean(),np.eye(39)[expected],np.eye(40)[p+1]])
    return cand[inds],np.asarray(f,dtype="f"),old_best,all_best
def collect(root,cap):
    ex,m,tid,blank,stride,rec=get_model()
    rows={k:[] for k in ("sub","del","ins")};audit=collections.Counter();seen={}
    for sp,clips in tree(root):
        # Same selection prefix as earlier event research, expanded to 72 per speaker.
        clips=sorted(clips,key=lambda z:hashlib.sha256(("event-sampling-v1:"+z[0].name).encode()).digest())[:cap]
        for g,a,w in clips:
            audit["scanned"]+=1
            gold=parse(g.read_text(encoding="utf-8-sig"));auto=parse(a.read_text(encoding="utf-8-sig"));matched=canonical(gold,auto)
            if matched is None or not auto or any(r[1]<0 for r in auto):audit["mismatch"]+=1;continue
            ref,gaps=matched;h=sha_file(w)
            if h in seen:
                if seen[h]!=sp:raise ValueError("cross speaker duplicate")
                continue
            seen[h]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768
            if sr!=16000:x=resample_poly(x,16000,sr)
            if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
            with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
            centers=(np.arange(len(lp))*stride+(rec-1)/2)/16000
            for i,r in enumerate(ref):
                _,e,y,k,*_=r
                if k not in ("none","substitution","deletion"):continue
                for kind in ("sub","del"):
                    truth=k==("substitution" if kind=="sub" else "deletion")
                    target=y if truth and kind=="sub" else -1
                    rows[kind].append((sp,truth,target,extract(lp,centers,auto,tid,blank,i,kind)))
            for i in range(1,len(ref)):
                gs=gaps[i]
                if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                rows["ins"].append((sp,bool(gs),gs[0] if gs else -1,extract(lp,centers,auto,tid,blank,i,"ins")))
            audit["used"]+=1
        print("WIDE_PROGRESS",json.dumps(dict(clips=audit["used"],rows={k:len(v) for k,v in rows.items()})),flush=True)
    return rows
def train(kind,rows):
    S=np.array([r[0] for r in rows]);T=np.array([r[1] for r in rows],bool);Y=np.array([r[2] for r in rows]);parts=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(parts==k) for k in ("fit","cal","dev")]
    X=[];owner=[];alt=[];target=[]
    old=np.full(len(rows),-2);wide=old.copy();cover=np.zeros(len(rows),bool)
    for i,r in enumerate(rows):
        if r[3] is None:continue
        p,z,old[i],wide[i]=r[3];X.extend(z);owner.extend([i]*len(p));alt.extend(p);target.extend(T[i]&(p==Y[i]));cover[i]=bool(T[i] and Y[i] in p)
    X=np.asarray(X,dtype="f");owner=np.asarray(owner);alt=np.asarray(alt);target=np.asarray(target)
    ff=np.flatnonzero(parts[owner]=="fit");assert len(set(target[ff]))==2
    print("WIDE_AUDIT",json.dumps(dict(kind=kind,positions=list(map(len,(f,c,d))),events=[int(T[i].sum()) for i in (f,c,d)],dev_old_top1=int((T[d]&(old[d]==Y[d])).sum()),dev_wide_top1=int((T[d]&(wide[d]==Y[d])).sum()),dev_shortlist_coverage=int(cover[d].sum()),candidate_rows=len(X))),flush=True)
    for name,model in [("candidate_lr",make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=250))),("candidate_hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762))]:
        model.fit(X[ff],target[ff])
        scores=np.full(len(rows),-1.);pred=np.full(len(rows),-2)
        held=np.flatnonzero(parts[owner]!="fit")
        prob=model.predict_proba(X[held])[:,1]
        for j,q in zip(held,prob):
            i=owner[j]
            if q>scores[i]:scores[i]=q;pred[i]=alt[j]
        exact=T&(pred==Y)
        gate,front=select(scores[c],exact[c],T[c],S[c])
        print("WIDE_RESULT",json.dumps(dict(kind=kind,arm=name,dev_top1_exact=int(exact[d].sum()),threshold=gate[0] if gate else None,development=metrics(scores[d],exact[d],T[d],S[d],gate[0] if gate else np.inf),frontier=metrics(scores[d],exact[d],T[d],S[d],front[0]) if front else None,binary_AP=float(average_precision_score(T[d],scores[d])),release_approved=False)),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=72);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);selftest()
    for kind,rows in collect(a.work,a.cap).items():train(kind,rows)
if __name__=="__main__":main()
