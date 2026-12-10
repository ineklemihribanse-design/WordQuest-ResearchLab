"""Insertion specialist: expanded, time-local and free-decode gap candidates.
Exact sequence CTC and ordered multi-phone gap evaluation, NC research only.
No raw audio, candidate scores, weights or speaker IDs exported.
"""
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from huggingface_hub import HfApi,snapshot_download
from transformers import AutoFeatureExtractor,AutoModelForCTC
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,norm
from full_l2_target_experts import tree,sha_file
from ctc_posterior_edits import posterior,seq_likelihood,gold_events
from sequence_multitask_ctc import consensus
from verifier_thresholds import select_threshold
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def top(v,n):return [int(i) for i in np.argsort(-v,kind="stable")[:n]]
def free(lp,blank,reverse):
    raw=lp.argmax(1);out=[]
    for i,k in enumerate(raw):
        if k!=blank and (i==0 or k!=raw[i-1]):out.append(reverse.get(int(k),40)+1)
    return out
def proposals(lp,ref,ids,blank):
    tok=[ids[k] for k in ref];post=posterior(lp,tok,blank)
    if post is None:return []
    base,p=post;reverse={v:k for k,v in ids.items()};hyp=free(lp,blank,reverse)
    _,fg,_=consensus([k+1 for k in ref],hyp)
    keys=[];features=[];seqs=[];N=len(ref);T=len(lp)
    mass=np.exp(lp);phones=list(sorted(ids));cols=[ids[k] for k in phones];pv=mass[:,cols]
    for j in range(N+1):
        w=p[:,2*j];near=w.copy()
        if j:near+=.2*p[:,2*j-1]
        if j<N:near+=.2*p[:,2*j+1]
        if near.sum()<1e-8:continue
        q=near/near.sum();loc=float(q@np.arange(T));spread=float(np.sqrt(q@((np.arange(T)-loc)**2)))
        # A bounded region determined solely by acoustic alignments.
        radius=max(3,min(15,math.ceil(2.5*spread)))
        lo=max(0,int(loc)-radius);hi=min(T,int(loc)+radius+1)
        pp=pv[lo:hi];avg=q@pv
        original=[phones[k] for k in top((near@lp[:,cols])/near.sum(),3)]
        wide=set(phones[k] for k in top(avg,10))
        peak=pp.max(0);wide.update(phones[k] for k in top(peak,8))
        bins=[v for v in np.array_split(pp,3) if len(v)]
        peaks=[[phones[k] for k in top(v.mean(0),3)] for v in bins]
        for a in peaks:wide.update(a)
        decoded=tuple(k-1 for k in fg[j]) if fg[j] else ()
        if any(k not in ids for k in decoded):decoded=()
        wide.update(original);wide.update(decoded)
        pair=set(itertools.product([phones[k] for k in top(avg,3)],repeat=2))
        if len(peaks)>=2:pair.update(itertools.product(peaks[0][:2],peaks[-1][:2]))
        triple=set(itertools.product(*[v[:2] for v in peaks])) if len(peaks)==3 else set()
        allc={(k,) for k in wide}|pair|triple
        if 1<=len(decoded)<=5:allc.add(decoded)
        # No gold labels are used in the candidate generator.
        prev=ref[j-1] if j else 39;nxt=ref[j] if j<N else 39
        for t in sorted(allc):
            one=len(t)==1;old=one and t[0] in original
            idx=[phones.index(k) for k in t];vals=avg[idx];pvmax=peak[idx]
            rank=min(np.flatnonzero(np.argsort(-avg)==k)[0] for k in idx)
            e=np.eye(40,dtype="f")
            f=np.r_[float(old),float(one),float(t==decoded),len(t),float(vals.mean()),float(vals.min()),float(pvmax.mean()),float(pvmax.min()),float(w.sum()),spread,float((q@mass[:,blank])),float(mass[lo:hi,blank].min()),rank,j/max(1,N),int(j==0 or j==N),int(prev in t or nxt in t),e[prev],e[nxt],e[t[0]],e[t[-1]]].astype("f")
            keys.append((j,t));features.append(f);seqs.append(tok[:j]+[ids[k] for k in t]+tok[j:])
    if not seqs:return []
    scores=np.asarray(seq_likelihood(lp,seqs,blank))-base
    return [(j,t,np.r_[np.clip(s,-100,100),f].astype("f")) for (j,t),f,s in zip(keys,features,scores) if np.isfinite(s)]
def selftest():
    rng=np.random.default_rng(5);raw=rng.normal(size=(20,40));lp=raw-logsumexp(raw,axis=1,keepdims=True)
    p=proposals(lp,[0,1],{k:k+1 for k in range(39)},0)
    assert p and any(len(t)>1 for j,t,f in p) and all(np.isfinite(f).all() for j,t,f in p)
    assert free(np.log(np.array([[.1,.8,.1],[.8,.1,.1],[.1,.8,.1]])),0,{1:0,2:1})==[1,1]
    emit("GAP_SELFTEST",passed=True)
def collect(root,cap):
    repo="Peacockery/hubert-base-phoneme-en";rev="132c3327b3150dc081f14035e1d31adb6db5074a"
    info=HfApi(token=False).model_info(repo,revision=rev,files_metadata=True)
    assert info.sha==rev and not info.private and not info.gated
    folder=snapshot_download(repo,revision=rev,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    vocab=json.loads((Path(folder)/"vocab.json").read_text());raw=collections.defaultdict(set)
    for k,v in vocab.items():
        if norm(k) in IDX:raw[IDX[norm(k)]].add(int(v))
    assert len(raw)==39
    blank=39;orig_blank=int(model.config.pad_token_id);merged=[sorted(raw[i]) for i in range(39)]+[[orig_blank]]
    used=[i for a in merged for i in a];assert len(set(used))==len(used)
    unknown=sorted(set(range(model.config.vocab_size))-set(used))
    if unknown:merged.append(unknown)
    ids={k:k for k in range(39)}
    rows=[];X=[];Y=[];G=[];A=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        clips=sorted(clips,key=lambda t:hashlib.sha256(("ctc-edit-v2:"+str(t[0].relative_to(root/"tree"))).encode()).digest())
        used=0
        for g,a,w in clips:
            if used>=cap:break
            lab=gold_events(parse(g.read_text(encoding="utf-8-sig")))
            if lab is None:continue
            ref,slots,gaps=lab;h=sha_file(w)
            if h in seen:
                assert seen[h]==sp;continue
            seen[h]=sp;sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768
            if sr!=16000:x=resample_poly(x,16000,sr).astype("f")
            if not .5<=len(x)/16000<=10 or not np.isfinite(x).all() or x.std()<1e-5:continue
            local={}
            for j,gold in enumerate(gaps):
                if gold is None:audit["opaque_gap"]+=1;continue
                local[j]=len(rows);rows.append((SPLIT[sp],sp,tuple(gold)))
            used+=1
            with torch.inference_mode():
                l=model(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
            lp=np.stack([logsumexp(l[:,a],axis=1) for a in merged],axis=1).astype("d")
            assert np.allclose(logsumexp(lp,axis=1),0,atol=1e-5)
            cand=proposals(lp,ref,ids,blank)
            if not cand:audit["uncovered"]+=1
            for j,t,f in cand:
                if j not in local:continue
                i=local[j];X.append(f);G.append(i);A.append(t);Y.append(t==rows[i][2])
            audit["clips"]+=1
        emit("GAP_PROGRESS",speakers=len({r[1] for r in rows}),clips=audit["clips"],gaps=len(rows),candidates=len(X))
    assert X and len({r[1] for r in rows})==24
    return rows,np.stack(X),np.array(G),A,np.array(Y,bool),dict(audit)
def run(rows,X,G,A,Y,audit):
    P=np.array([r[0] for r in rows]);S=np.array([r[1] for r in rows]);gold=[r[2] for r in rows];event=np.array([bool(t) for t in gold]);lens=np.array([len(t) for t in gold])
    f=np.flatnonzero(P[G]=="fit");c=np.flatnonzero(P=="cal");d=np.flatnonzero(P=="dev")
    assert Y[f].sum()>=10 and len(set(S[G[f]]))>=3
    scopes={"old3":X[:,1]>0.5,"wide_single":X[:,2]>0.5,"multi":np.ones(len(Y),bool)}
    support={}
    for name,mask in scopes.items():
        cover=np.zeros(len(P),bool);cover[G[Y&mask]]=True
        support[name]={k:dict(covered=int((cover&(P==k)).sum()),gold=int((event&(P==k)).sum()),multi_covered=int((cover&(P==k)&(lens>1)).sum()),multi_gold=int(((P==k)&(lens>1)).sum())) for k in ("fit","cal","dev")}
    emit("GAP_CANDIDATE_SUPPORT",support=support,audit=audit)
    def report(name,prob,mask):
        score=np.full(len(P),-np.inf);pred=[() for _ in P]
        for i in np.flatnonzero(mask):
            g=G[i]
            if prob[i]>score[g]:score[g]=prob[i];pred[g]=A[i]
        exact=np.array([bool(g) and g==p for g,p in zip(gold,pred)])
        def metric(ix,t):
            a=np.isfinite(score[ix])&(score[ix]>=t);hit=a&exact[ix];tp=int(hit.sum());n=int(a.sum())
            return dict(tp=tp,fp=n-tp,fn=int(event[ix].sum())-tp,precision=tp/n if n else None,recall=tp/max(1,int(event[ix].sum())),clean_far=int((a&~event[ix]).sum())/max(1,int((~event[ix]).sum())),multi_exact=int((hit&(lens[ix]>1)).sum()),multi_gold=int((lens[ix]>1).sum()),exact_phone_recall=int(lens[ix][hit].sum())/max(1,int(lens[ix].sum())),true_speakers=len(set(S[ix][hit])))
        pol={}
        for k,pr,rr,far in (("far002",0.,0.,.002),("stage1",.8,.15,.002),("strict",.95,.6,.002),("recall50",0.,.5,1.)):
            t=select_threshold(score[c],exact[c],event[c],event[c].astype(int),S[c],pr,rr,far,objective="precision" if k=="recall50" else "recall",wilson_min=.8 if k=="strict" else 0.,min_alerts=10,min_speakers=3)
            pol[k]=dict(threshold=t,cal=metric(c,t),dev=metric(d,t)) if t is not None else None
        return dict(arm=name,policies=pol,release_approved=False)
    results=[]
    for scope,mask in scopes.items():
        ff=f[mask[f]]
        if Y[ff].sum()<8:results.append(dict(arm=scope,status="insufficient_fit",release_approved=False));continue
        for method in ("lr","hgb"):
            def model():
                return make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=400)) if method=="lr" else HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762)
            def fit(m,ix,weights):
                kw={"logisticregression__sample_weight":weights} if method=="lr" else {"sample_weight":weights}
                return m.fit(X[ix],Y[ix],**kw)
            m=fit(model(),ff,np.ones(len(ff)));results.append(report(scope+"_"+method,m.predict_proba(X)[:,1],mask))
            oof=np.zeros(len(ff))
            for tr,va in GroupKFold(3).split(ff,groups=S[G[ff]]):
                if len(np.unique(Y[ff[tr]]))<2:continue
                mm=fit(model(),ff[tr],np.ones(len(tr)));oof[va]=mm.predict_proba(X[ff[va]])[:,1]
            weights=np.where(Y[ff],2.,1.+8*oof**2)
            m=fit(model(),ff,weights);results.append(report(scope+"_"+method+"_hard",m.predict_proba(X)[:,1],mask))
    for r in results:emit("GAP_RESULT",**r)
    return dict(support=support,audit=audit,comparisons=results,release_approved=False)
def main():
    a=argparse.ArgumentParser();a.add_argument("--work",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--cap",type=int,default=48);a.add_argument("--selftest",action="store_true");x=a.parse_args()
    torch.set_num_threads(2);selftest()
    if x.selftest:return
    x.work.mkdir(parents=True,exist_ok=True);r=run(*collect(x.work,x.cap));x.out.write_text(json.dumps(r,allow_nan=False));assert r["comparisons"]
if __name__=="__main__":main()
