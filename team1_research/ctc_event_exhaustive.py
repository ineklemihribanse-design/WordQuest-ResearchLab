"""Research-only L2-ARCTIC event diagnostics using local CTC sequence sums.
Automatic boundaries only for features; human labels only for supervision.
No per-record outputs, no weights uploaded. Reused speaker dev, not final test.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
import torch
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,norm
from full_l2_target_experts import tree,sha_file
PIN="132c3327b3150dc081f14035e1d31adb6db5074a"
def ctc(lp,seq,blank):
    # Exact forward sum over paths for the local frame window, not Viterbi.
    path=np.full(2*len(seq)+1,blank,dtype=int);path[1::2]=seq
    p=np.full(len(path),-np.inf);p[0]=0
    allow=np.zeros(len(path),bool)
    if len(path)>2:allow[2:]=(path[2:]!=blank)&(path[2:]!=path[:-2])
    for row in lp:
        one=np.r_[-np.inf,p[:-1]]
        two=np.full(len(path),-np.inf)
        if len(path)>2:two[2:]=p[:-2]
        two[~allow]=-np.inf
        p=np.logaddexp(np.logaddexp(p,one),two)+row[path]
    return float(np.logaddexp(p[-1],p[-2]) if len(p)>1 else p[-1])

def ctc_many(lp,seqs,blank):
    lens=np.array([2*len(s)+1 for s in seqs])
    path=np.full((len(seqs),int(lens.max())),blank,dtype=int)
    for i,s in enumerate(seqs):path[i,1:lens[i]:2]=s
    valid=np.arange(path.shape[1])[None,:]<lens[:,None]
    p=np.full(path.shape,-np.inf);p[:,0]=0
    allow=np.zeros(path.shape,bool)
    allow[:,2:]=(path[:,2:]!=blank)&(path[:,2:]!=path[:,:-2])
    for row in lp:
        one=np.pad(p[:,:-1],((0,0),(1,0)),constant_values=-np.inf)
        two=np.full_like(p,-np.inf)
        two[:,2:]=p[:,:-2];two[~allow]=-np.inf
        p=np.logaddexp(np.logaddexp(p,one),two)+row[path]
        p[~valid]=-np.inf
    a=p[np.arange(len(seqs)),lens-1]
    b=p[np.arange(len(seqs)),np.maximum(0,lens-2)]
    return np.where(lens>1,np.logaddexp(a,b),a)
def exhaustive_test():
    rng=np.random.default_rng(762)
    lp=np.log(rng.dirichlet(np.ones(5),size=8))
    seqs=[[],[1],[1,1],[2,3],[1,2,1],[1,2,3,4]]
    assert np.allclose(ctc_many(lp,seqs,0),[ctc(lp,s,0) for s in seqs],atol=1e-10)
    print("BATCH_CTC_SELFTEST: OK",flush=True)

def selftest():
    # Exhaustively sum all length-3 paths with a tiny vocabulary.
    import itertools
    lp=np.log(np.array([[.3,.5,.2],[.4,.2,.4],[.1,.7,.2]]))
    for seq in ([],[1],[1,1],[1,2]):
        values=[]
        for path in itertools.product(range(3),repeat=3):
            collapsed=[v for i,v in enumerate(path) if v!=0 and (i==0 or v!=path[i-1])]
            if collapsed==seq:values.append(sum(lp[i,v] for i,v in enumerate(path)))
        assert abs(ctc(lp,seq,0)-logsumexp(values))<1e-9
    print("CTC_FORWARD_SUM_SELFTEST: OK",flush=True)
def get_model():
    torch.set_num_threads(2)
    folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision=PIN,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    m=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    vocab=json.load(open(folder+"/vocab.json"));ids={}
    for t,i in vocab.items():
        q=norm(t)
        if q in IDX:
            assert q not in ids;ids[q]=i
    assert set(ids)==set(PHONES)
    stride=1;rec=1
    for k,s in zip(m.config.conv_kernel,m.config.conv_stride):rec+=(k-1)*stride;stride*=s
    return ex,m,np.array([ids[p] for p in PHONES]),m.config.pad_token_id,stride,rec
def canonical(gold,auto):
    ref=[];gaps=[[]]
    for row in gold:
        if row[3]=="insertion":gaps[-1].append(row[2])
        else:ref.append(row);gaps.append([])
    if [r[0] for r in ref]!=[r[0] for r in auto]:return None
    return ref,gaps
def features(lp,centers,auto,tid,blank,i,kind):
    n=len(auto)
    if kind=="ins":
        left=i-1;right=i
        if not(0<=left<right<n):return None
        e=[auto[left][1],auto[right][1]]
        l=auto[left][4];r=auto[right][5];pivot=(auto[left][5]+auto[right][4])/2
        a,b=pivot-.045,pivot+.045
        seq=tid[e].tolist();k=1
    else:
        left=max(0,i-1);right=min(n-1,i+1)
        e=[z[1] for z in auto[left:right+1]]
        l=auto[left][4];r=auto[right][5];a,b=auto[i][4:6]
        seq=tid[e].tolist();k=i-left
    if not(0<=l<r and 0<=a<b and r-l<=2.):return None
    ix=np.flatnonzero((centers>=max(0,l-.015))&(centers<=r+.015))
    focus=np.flatnonzero((centers>=max(0,a-.02))&(centers<=b+.02))
    if len(ix)<3 or len(focus)<1:return None
    local=lp[ix];q=lp[focus][:,tid]
    ref=ctc(local,seq,blank)
    if not np.isfinite(ref):return None
    # Candidate alternatives depend only on automatic acoustic evidence.
    rank=np.argsort(-np.max(q,axis=0))
    if kind=="del":alts=[(-1,seq[:k]+seq[k+1:])]
    elif kind=="sub":alts=[(int(z),seq[:k]+[tid[z]]+seq[k+1:]) for z in rank if z!=auto[i][1]]
    else:alts=[(int(z),seq[:k]+[tid[z]]+seq[k:]) for z in rank]
    scores=ctc_many(local,[h for _,h in alts],blank)
    if not np.isfinite(scores).any():return None
    j=int(np.argmax(scores));alt=int(alts[j][0]);s=scores[j]
    others=[v for k2,v in enumerate(scores) if k2!=j and np.isfinite(v)]
    margin=s-max(others) if others else 0.
    expected=auto[i][1] if kind!="ins" else auto[i-1][1]
    e2=auto[i][1] if kind=="ins" else (auto[i+1][1] if i+1<n else -1)
    blank_mean=float(np.exp(lp[focus,blank]).mean())
    feat=np.r_[np.clip((s-ref)/len(ix),-30,30),np.clip(s-ref,-80,80),np.clip(margin,-80,80),blank_mean,np.log(max(b-a,.005)),len(focus),np.exp(q.max(1)).mean(),np.eye(39)[expected],np.eye(40)[e2+1],np.eye(40)[alt+1]]
    return feat.astype("f"),alt
def collect(root,cap):
    ex,m,tid,blank,stride,rec=get_model()
    rows={k:[] for k in ("sub","del","ins")};audit=collections.Counter();seen={}
    for sp,clips in tree(root):
        clips=sorted(clips,key=lambda z:hashlib.sha256(("event-sampling-v1:"+z[0].name).encode()).digest())[:cap]
        for g,a,w in clips:
            audit["clips_attempted"]+=1
            gold=parse(g.read_text(encoding="utf-8-sig"));auto=parse(a.read_text(encoding="utf-8-sig"))
            matched=canonical(gold,auto)
            if matched is None or not auto or any(r[1]<0 for r in auto):audit["canonical_mismatch"]+=1;continue
            ref,gaps=matched
            h=sha_file(w)
            if h in seen:
                if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
                continue
            seen[h]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768
            if sr!=16000:x=resample_poly(x,16000,sr)
            if not .5<=len(x)/16000<=15 or not np.isfinite(x).all():continue
            with torch.inference_mode():lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
            centers=(np.arange(len(lp))*stride+(rec-1)/2)/16000
            # All eligible positions, including model failures as abstentions, enter event denominators.
            for i,r in enumerate(ref):
                _,e,y,k,*_=r
                if k not in ("none","substitution","deletion"):continue
                for kind in ("sub","del"):
                    truth=(k=="substitution" if kind=="sub" else k=="deletion")
                    target=y if truth and kind=="sub" else -1
                    z=features(lp,centers,auto,tid,blank,i,kind)
                    rows[kind].append((sp,e,truth,target,z))
            for i in range(1,len(ref)):
                gs=gaps[i]
                if len(gs)>1 or (gs and gs[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
                z=features(lp,centers,auto,tid,blank,i,"ins")
                rows["ins"].append((sp,ref[i-1][1],bool(gs),gs[0] if gs else -1,z))
            audit["clips_used"]+=1
        print("EVENT_PROGRESS",json.dumps(dict(clips=audit["clips_used"],attempted=audit["clips_attempted"],rows={k:len(v) for k,v in rows.items()})),flush=True)
    print("EVENT_AUDIT",json.dumps(dict(audit=audit,events={k:sum(r[2] for r in v) for k,v in rows.items()},scope="internal gaps only; unambiguous single insertions; reused dev")),flush=True)
    return rows
def make():
    return make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=300))
def metrics(score,exact,truth,S,threshold):
    a=score>=threshold;tp=int((a&exact).sum());fp=int(a.sum())-tp;fn=int(truth.sum())-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/max(1,tp+fn),negative_far=float((a&~truth).sum()/max(1,(~truth).sum())),true_speakers=len(set(S[a&exact])),alerts=int(a.sum()))
def select(score,exact,truth,S,min_alerts=20,goal=.95):
    best=None;front=None
    for t in np.unique(np.r_[np.linspace(0,1,151),np.quantile(score,np.linspace(.5,1,151))]):
        if t<0:continue
        m=metrics(score,exact,truth,S,t);n=m["alerts"]
        if n and m["negative_far"]<=.002 and (front is None or m["tp"]>front[1]["tp"]):front=(float(t),m)
        if n<min_alerts or m["true_speakers"]<3 or m["precision"]<goal or m["negative_far"]>=.01:continue
        q=m["precision"];low=(q+1.96**2/(2*n)-1.96*np.sqrt(q*(1-q)/n+1.96**2/(4*n*n)))/(1+1.96**2/n)
        if low>=.8 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
    return best,front
def train(kind,rows):
    S=np.array([r[0] for r in rows]);E=np.array([r[1] for r in rows]);T=np.array([r[2] for r in rows],bool)
    valid=np.array([r[4] is not None for r in rows],bool)
    X=np.stack([r[4][0] if r[4] is not None else np.zeros(126,dtype="f") for r in rows])
    P=np.array([r[4][1] if r[4] is not None else -2 for r in rows])
    exact=T&valid&((P==np.array([r[3] for r in rows])) if kind!="del" else True)
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    ff=f[valid[f]]
    if min(T[f].sum(),T[c].sum(),T[d].sum())<10 or len(set(exact[ff]))<2:
        print("EVENT_INSUFFICIENT",kind,flush=True);return
    print("EVENT_SPLIT",json.dumps(dict(kind=kind,positions=list(map(len,(f,c,d))),events=[int(T[i].sum()) for i in (f,c,d)],candidate_supported=[int(exact[i].sum()) for i in (f,c,d)],feature_coverage=[int(valid[i].sum()) for i in (f,c,d)],speakers=[len(set(S[i])) for i in (f,c,d)])),flush=True)
    oof=np.zeros(len(ff))
    for a,b in GroupKFold(n_splits=3).split(ff,groups=S[ff]):
        mm=make().fit(X[ff[a]],exact[ff[a]])
        oof[b]=mm.predict_proba(X[ff[b]])[:,1]
    for arm,m in [("logistic",make()),("hard_negative",make()),("hard_negative_hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762))]:
        weights=np.ones(len(ff))
        if arm!="logistic":weights=np.where(exact[ff],2.,1.+8*oof**2)
        if arm=="hard_negative_hgb":m.fit(X[ff],exact[ff],sample_weight=weights)
        else:m.fit(X[ff],exact[ff],logisticregression__sample_weight=weights)
        score=np.full(len(rows),-1.)
        for i in (c,d):
            v=i[valid[i]]
            score[v]=m.predict_proba(X[v])[:,1]
        best,front=select(score[c],exact[c],T[c],S[c])
        result=metrics(score[d],exact[d],T[d],S[d],best[0] if best else np.inf)
        # Target-specific thresholds; missing support forces abstention.
        thresholds={};ds=np.full(len(d),-1.)
        for k in range(39):
            ci=c[E[c]==k];di=np.flatnonzero(E[d]==k)
            if len(ci)<100 or T[ci].sum()<30:continue
            gate,_=select(score[ci],exact[ci],T[ci],S[ci])
            if gate is not None:
                thresholds[k]=gate[0]
                idx=d[di];ds[di]=np.where(score[idx]>=gate[0],score[idx],-1.)
        print("EVENT_RESULT",json.dumps(dict(kind=kind,arm=arm,threshold=best[0] if best else None,development=result,frontier=metrics(score[d],exact[d],T[d],S[d],front[0]) if front else None,binary_AP=float(average_precision_score(T[d],score[d])),exact_AP=float(average_precision_score(exact[d],score[d])) if exact[d].any() else None,target_threshold_count=len(thresholds),target_calibrated_dev=metrics(ds,exact[d],T[d],S[d],0.),release_approved=False)),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=48);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    selftest();exhaustive_test()
    for kind,rows in collect(a.work,a.cap).items():train(kind,rows)
if __name__=="__main__":main()
