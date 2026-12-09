"""Exact CTC alternative-sequence likelihoods and posterior windows on L2-ARCTIC.
Research only (CC BY-NC); no recordings, speaker IDs or feature/model artifacts.
Sub/insert/delete events evaluated separately; unsupported gold remains a miss.
The selected speaker-held development cohort has already been used, not a sealed test.
"""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from transformers import AutoModelForCTC,AutoFeatureExtractor
from huggingface_hub import snapshot_download
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,norm,align
from full_l2_target_experts import tree,sha_file

MODELS={"hubert":("Peacockery/hubert-base-phoneme-en","132c3327b3150dc081f14035e1d31adb6db5074a"),"wav2vec2":("OpenPronounce/wav2vec2-base-phones-en","2e12ec2f203c8bf6019647add921482fa593da21")}
def posterior(lp,ref,blank):
    z=np.full(2*len(ref)+1,blank,dtype=int);z[1::2]=ref
    T=len(lp);L=len(z)
    if T<1:return None
    a=np.full((T,L),-np.inf);b=np.full((T,L),-np.inf)
    a[0,:2]=lp[0,z[:2]]
    allow=np.r_[[False,False],(z[2:]!=blank)&(z[2:]!=z[:-2])]
    for i in range(1,T):
        p=a[i-1];two=np.r_[[-np.inf,-np.inf],p[:-2]];two[~allow]=-np.inf
        a[i]=np.logaddexp(np.logaddexp(p,np.r_[-np.inf,p[:-1]]),two)+lp[i,z]
    total=float(np.logaddexp(a[-1,-1],a[-1,-2]))
    if not np.isfinite(total):return None
    b[-1,-2:]=0
    for i in range(T-2,-1,-1):
        q=b[i+1]+lp[i+1,z];two=np.r_[q[2:],[-np.inf,-np.inf]]
        two[~np.r_[allow[2:],[False,False]]]=-np.inf
        b[i]=np.logaddexp(np.logaddexp(q,np.r_[q[1:],-np.inf]),two)
    p=np.exp(a+b-total)
    assert np.allclose(p.sum(1),1,atol=1e-4)
    return total,p

def seq_likelihood(lp,refs,blank):
    ans=[];T=len(lp)
    for i in range(0,len(refs),24):
        seq=refs[i:i+24]
        ls=torch.tensor([len(x) for x in seq],dtype=torch.long)
        y=torch.tensor([v for x in seq for v in x],dtype=torch.long)
        x=torch.from_numpy(lp.astype("f"))[:,None,:].expand(T,len(seq),lp.shape[1]).contiguous()
        q=-torch.nn.functional.ctc_loss(x,y,torch.full((len(seq),),T,dtype=torch.long),ls,blank=blank,reduction="none",zero_infinity=False)
        ans.extend(q.numpy().tolist())
    return ans
def self_test():
    rng=np.random.default_rng(762)
    for ref in ([1],[1,1],[1,2,1],[2,1,2]):
        a=rng.normal(size=(12,4));lp=a-logsumexp(a,axis=1,keepdims=True)
        total,p=posterior(lp,ref,0)
        assert abs(total-seq_likelihood(lp,[ref],0)[0])<2e-5
        assert np.allclose(p.sum(1),1)
    print("POSTERIOR_SELFTEST: PASS four cases including repeated phones",flush=True)
def gold_events(rows):
    ref=[];slots=[];gaps=[[]]
    for _,e,y,k,lo,hi in rows:
        if k=="insertion":
            if y<0:gaps[-1]=None
            elif gaps[-1] is not None:gaps[-1].append(y)
            continue
        if e<0:return None
        ref.append(e)
        if k=="none" and y==e:slots.append([])
        elif k=="substitution" and y>=0 and y!=e:slots.append([y])
        elif k=="deletion":slots.append([39])
        else:slots.append(None)
        gaps.append([])
    if not 2<=len(ref)<=120:return None
    return ref,slots,gaps
def choose(lp,w,ids,exclude=None):
    if w.sum()<1e-9:return []
    q=(lp*w[:,None]).sum(0)/w.sum()
    return sorted([i for i in ids if i!=exclude],key=lambda i:q[ids[i]],reverse=True)[:3]
def propose(lp,ref,ids,blank,post):
    tok=[ids[e] for e in ref];total,p=post
    vsp=align(lp,tok,blank)
    if vsp is None:return None
    out=[];variants=[]
    # Candidate generation depends on the reference and acoustic evidence only.
    for j,e in enumerate(ref):
        w=p[:,2*j+1];q=(lp*w[:,None]).sum(0)/max(w.sum(),1e-9)
        v=lp[vsp[j]].mean(0);best=set(choose(lp,w,ids,e))
        best.update(sorted([i for i in ids if i!=e],key=lambda i:v[ids[i]],reverse=True)[:2])
        # An actual deletion has an alternative sequence without the target.
        for alt in sorted(best|{39}):
            a=blank if alt==39 else ids[alt]
            variant=tok[:j]+([] if alt==39 else [a])+tok[j+1:]
            feat=[q[a]-q[ids[e]],v[a]-v[ids[e]],q[a],q[ids[e]],float(w.sum()),len(vsp[j]),float(np.max(w)),0.,float(alt==39)]
            out.append((j,alt,e,feat));variants.append(variant)
    for j in range(len(ref)+1):
        w=p[:,2*j]
        # Exact insertion likelihood is computed over the entire utterance.
        # If the canonical gap is very narrow, add neighbors for candidate discovery.
        near=w.copy()
        if j>0:near+=.15*p[:,2*j-1]
        if j<len(ref):near+=.15*p[:,2*j+1]
        if near.sum()<1e-9:continue
        q=(lp*near[:,None]).sum(0)/near.sum()
        for alt in choose(lp,near,ids):
            a=ids[alt];variant=tok[:j]+[a]+tok[j:]
            feat=[q[a]-q[blank],q[a]-q[blank],q[a],q[blank],float(w.sum()),0.,float(np.max(w)),1.,0.]
            out.append((len(ref)+j,alt,40,feat));variants.append(variant)
    zz=seq_likelihood(lp,variants,blank)
    result=[]
    for (j,alt,e,feat),z in zip(out,zz):
        if not np.isfinite(z):continue
        f=np.r_[np.clip(z-total,-80,80),np.asarray(feat),np.eye(41)[e],np.eye(40)[alt]]
        result.append((j,alt,f.astype("f")))
    return result
def collect(root,kind,common):
    repo,rev=MODELS[kind]
    folder=snapshot_download(repo,revision=rev,allow_patterns=["config.json","model.safetensors","pytorch_model.bin","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    m=AutoModelForCTC.from_pretrained(folder,local_files_only=True).eval()
    vocab=json.load(open(folder+"/vocab.json"));raw_ids=collections.defaultdict(set)
    for k,v in vocab.items():
        p=norm(k)
        if p in IDX:raw_ids[IDX[p]].add(int(v))
    raw_blank=int(m.config.pad_token_id);dim=int(m.config.vocab_size)
    assert len(raw_ids)==(39 if kind=="hubert" else 38)
    keys=sorted(raw_ids);used={raw_blank};merged=[]
    for k in keys:
        a=sorted(raw_ids[k]);assert not used.intersection(a) and min(a)>=0 and max(a)<dim
        used.update(a);merged.append(a)
    ids={k:i for i,k in enumerate(keys)};blank=len(merged);merged.append([raw_blank])
    unknown=sorted(set(range(dim))-used)
    if unknown:merged.append(unknown)
    if common:ids.pop(IDX["ER"],None)
    print("EDIT_INVENTORY",json.dumps(dict(model=kind,supported=len(ids),common=common,merged_stress_phone_groups=sum(len(v)>1 for v in raw_ids.values()),unknown_raw_tokens=len(unknown),normalized_frame_ctc=True)),flush=True)
    X=[];Y=[];G=[];A=[];groups=[];audit=collections.Counter();seen={}
    for sp,clips in tree(root):
        # A fixed hash sample, not selected by the presence of errors.
        clips=sorted(clips,key=lambda t:hashlib.sha256(("ctc-edit-v2:"+str(t[0].relative_to(root/"tree"))).encode()).digest())
        usable=0
        for g,a,w in clips:
            if usable>=(36 if SPLIT[sp]=="fit" else 28):break
            audit["scanned"]+=1
            lab=gold_events(parse(g.read_text(encoding="utf-8-sig")))
            if lab is None:audit["unknown_canonical"]+=1;continue
            ref,slots,gaps=lab
            if any(e not in ids for e in ref):audit["unsupported_reference"]+=1;continue
            h=sha_file(w)
            if h in seen:
                if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
                continue
            seen[h]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:audit["audio"]+=1;continue
            x=x.astype("f")/32768
            if sr!=16000:x=resample_poly(x,16000,sr)
            if not .5<=len(x)/16000<=12 or not np.isfinite(x).all():audit["audio"]+=1;continue
            with torch.inference_mode():
                raw_lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
            # Normalize stress variants BEFORE CTC using sum of frame mass.
            # Unknown tokens are kept separate from blank, never silently dropped.
            assert raw_lp.shape[1]==dim
            lp=np.stack([logsumexp(raw_lp[:,a],axis=1) for a in merged],axis=1)
            assert np.allclose(logsumexp(lp,axis=1),0,atol=1e-5)
            # Register every known event before alignment, including failures.
            # The cap depends on eligible audio, not model success.
            local={}
            for j,gold in enumerate(slots+gaps):
                if gold is None:audit["masked_group"]+=1;continue
                local[j]=len(groups)
                groups.append((sp,j>=len(ref),gold))
                audit["gold_insert" if j>=len(ref) else "gold_delete" if gold==[39] else "gold_sub"]+=len(gold)
            usable+=1;audit["eligible_clips"]+=1
            refids=[ids[e] for e in ref];p=posterior(lp,refids,blank)
            if p is None:audit["impossible_ctc"]+=1;continue
            cand=propose(lp,ref,ids,blank,p)
            if cand is None:audit["viterbi_fail"]+=1;continue
            for j,alt,f in cand:
                if j not in local:continue
                ix=local[j];gold=groups[ix][2]
                X.append(f);Y.append(alt in gold);G.append(ix);A.append(alt)
            audit["usable_clips"]+=1
        print("EDIT_PROGRESS",json.dumps(dict(speakers=len({r[0] for r in groups}),clips=audit["usable_clips"],groups=len(groups),candidates=len(X))),flush=True)
    assert groups and X
    print("EDIT_BANK",json.dumps(dict(audit=audit,groups=len(groups),candidates=len(X),positive_candidates=sum(Y))),flush=True)
    return np.stack(X),np.array(Y),np.array(G),np.array(A),groups
def select_scores(p,G,A,n):
    score=np.full(n,-1.);pred=np.full(n,-1,dtype=int)
    for q,g,a in zip(p,G,A):
        if q>score[g]:score[g]=q;pred[g]=a
    return score,pred
def evaluate(score,pred,groups,part,t,kind=None):
    tp=fp=fn=clean=clean_fp=0;sp=set();by=collections.defaultdict(collections.Counter)
    for i in part:
        s,gap,gold=groups[i];a=pred[i]
        gold_kind="insert" if gap else "delete" if gold==[39] else "sub"
        pred_kind="insert" if gap else "delete" if a==39 else "sub"
        if kind is None or gold_kind==kind:fn+=len(gold);by[gold_kind]["gold"]+=len(gold)
        # Slot clean opportunities are shared for both substitution and deletion.
        relevant_clean=(kind is None or (gap and kind=="insert") or (not gap and kind in ("sub","delete")))
        if relevant_clean and not gold:clean+=1
        if score[i]<t or a<0 or (kind is not None and pred_kind!=kind):continue
        if a in gold:tp+=1;fn-=1;sp.add(s);by[pred_kind]["tp"]+=1
        else:fp+=1;by[pred_kind]["fp"]+=1;clean_fp+=not gold
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,clean_far=clean_fp/max(1,clean),true_speakers=len(sp),by_type={k:dict(v) for k,v in by.items()})
def report(name,score,pred,groups):
    part={k:np.array([i for i,r in enumerate(groups) if SPLIT[r[0]]==k]) for k in ("fit","cal","dev")}
    for kind in (None,"sub","delete","insert"):
        c,d=part["cal"],part["dev"];best=None;front=None
        cand=c[score[c]>=0]
        if not len(cand):continue
        for t in np.unique(np.r_[np.linspace(0,1,101),np.quantile(score[cand],np.linspace(.5,1,101))]):
            m=evaluate(score,pred,groups,c,t,kind);n=m["tp"]+m["fp"]
            if n and m["clean_far"]<=.002 and (front is None or m["tp"]>front[1]["tp"]):front=(float(t),m)
            if n<20 or m["true_speakers"]<3 or m["precision"]<.95 or m["clean_far"]>=.01:continue
            q=m["precision"];lo=(q+1.96**2/(2*n)-1.96*np.sqrt(q*(1-q)/n+1.96**2/(4*n*n)))/(1+1.96**2/n)
            if lo>=.8 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
        print("EDIT_RESULT",json.dumps(dict(arm=name,kind=kind or "all",threshold=best[0] if best else None,calibration=best[1] if best else None,development=evaluate(score,pred,groups,d,best[0] if best else np.inf,kind),frontier=evaluate(score,pred,groups,d,front[0],kind) if front else None,release_approved=False)),flush=True)
def train(X,Y,G,A,groups):
    sp=np.array([groups[g][0] for g in G]);fit=np.flatnonzero([SPLIT[s]=="fit" for s in sp]);test=np.flatnonzero([SPLIT[s]!="fit" for s in sp])
    assert Y[fit].sum()>=30 and Y[test].sum()>=30
    # Three comparisons: local Viterbi, posterior, full edit likelihood.
    for name,cols in [("local_viterbi",np.arange(2,X.shape[1])),("posterior_without_edit",np.arange(1,X.shape[1])),("full_sequence_edit",np.arange(X.shape[1]))]:
        # Do not accidentally include posterior in local baseline.
        if name=="local_viterbi":cols=np.r_[2,6,8,9,10:X.shape[1]]
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762)
        m.fit(X[fit][:,cols],Y[fit]);p=m.predict_proba(X[test][:,cols])[:,1]
        s,a=select_scores(p,G[test],A[test],len(groups));report(name,s,a,groups)
    # Out-of-fold hard negatives: candidate scores from other fit speakers only.
    oof=np.zeros(len(fit))
    for a,b in GroupKFold(n_splits=3).split(fit,groups=sp[fit]):
        m=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,l2_regularization=5,random_state=762).fit(X[fit[a]],Y[fit[a]])
        oof[b]=m.predict_proba(X[fit[b]])[:,1]
    w=np.where(Y[fit],3.,1.+8*oof**2)
    m=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=5,random_state=762).fit(X[fit],Y[fit],sample_weight=w)
    p=m.predict_proba(X[test])[:,1];s,a=select_scores(p,G[test],A[test],len(groups));report("full_edit_hard_negative",s,a,groups)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--model",choices=MODELS,required=True);p.add_argument("--common",action="store_true");a=p.parse_args()
    torch.set_num_threads(2);self_test();a.work.mkdir(parents=True,exist_ok=True)
    train(*collect(a.work,a.model,a.common))
if __name__=="__main__":main()
