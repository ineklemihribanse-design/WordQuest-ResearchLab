"""Official SLR101 human insertion consensus, interior word gaps only.
Fit-only detector training, exact inserted identity from five original votes.
No ambiguity is treated as clean. No raw row, audio or weight export.
Official test speakers reused, not independent acceptance."""
import argparse,collections,hashlib,io,json,math,tarfile
from pathlib import Path,PurePosixPath
import numpy as np,torch,soundfile as sf
from scipy.signal import resample_poly
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from official_slr101_expert_agreement_v1 import download,index,one,read,norm,tokens,emit
from expert_vote_training_v2 import posterior,MODEL,REV,PHONE,PID,ARCHIVE_SHA
from ctc_event_hard_negatives import ctc
from boundary_edit_specialists_v2 import ctc_batch
from decisionlab_score_audit import choose,stats

def gap_votes(text,ref):
    seq=[];gaps=[[]]
    for tok in tokens(text):
        if tok.startswith("[") and tok.endswith("]"):
            p=norm(tok[1:-1])
            if p not in PID:return None
            gaps[-1].append(PID[p]);continue
        p=norm(tok[1:-1] if (tok.startswith("(") and tok.endswith(")")) or (tok.startswith("{") and tok.endswith("}")) else tok)
        if p not in PID:return None
        seq.append(p);gaps.append([])
    return [tuple(g) for g in gaps] if seq==ref else None

def label(v):
    n=sum(bool(z) for z in v)
    single=collections.Counter(z[0] for z in v if len(z)==1)
    y=next((p for p,c in single.items() if c>=3),-1)
    return n>=3,n==0,y,n/5

def selftest():
    assert gap_votes("B EH [L] R",["B","EH","R"])==[(),(),(PID["L"],),()]
    assert gap_votes("B (EH) {R}",["B","EH","R"])==[(),(),(),()]
    assert gap_votes("B EH R",["B","AH","R"]) is None
    assert label([(1,),(1,),(1,),(),()])==(True,False,1,.6)
    assert label([(1,),(2,),(3,),(),()])==(True,False,-1,.6)
    assert label([(),(),(),(),()])==(False,True,-1,0.)
    assert label([(1,),(),(),(),()])==(False,False,-1,.2)
    emit("INSERTION_SELFTEST",passed=True)

def manifest(path):
    with tarfile.open(path,"r:gz") as t:
        idx=index(t);detail=json.loads(read(t,idx,one(idx,"scores-detail.json")).decode("utf-8-sig"))
        scores=json.loads(read(t,idx,one(idx,"scores.json")).decode("utf-8-sig"))
        splits={k:dict(s.split() for s in read(t,idx,one(idx,k+"/utt2spk")).decode("utf-8-sig").splitlines() if s.strip()) for k in ("train","test")}
    assert all(len(v)==2500 for v in splits.values()) and not set(splits["train"].values())&set(splits["test"].values())
    cal=set(sorted(set(splits["train"].values()),key=lambda s:hashlib.sha256(("so762-cal:"+s).encode()).hexdigest())[:31])
    out={};audit=collections.defaultdict(collections.Counter)
    for split,rows in splits.items():
        for u,sp in rows.items():
            part="dev" if split=="test" else "cal" if sp in cal else "fit"
            ref=[];gaps=[];c=audit[part]
            dw=detail[u]["words"];sw=scores[u]["words"];assert len(dw)==len(sw)
            for a,b in zip(dw,sw):
                p=[norm(v) for v in tokens(a["ref-phones"])]
                assert p==[norm(v) for v in tokens(b["phones"])] and all(v in PID for v in p)
                votes=[gap_votes(v,p) for v in a["phones"]]
                if len(votes)!=5 or any(v is None for v in votes):c["unresolved_words"]+=1
                else:
                    c["edge_insertion_votes_excluded"]+=sum(len(v[0])+len(v[-1]) for v in votes)
                    for j in range(1,len(p)):
                        v=[z[j] for z in votes];event,clean,y,fraction=label(v)
                        gaps.append((len(ref)+j,event,clean,y,fraction));c["gaps"]+=1;c["majority_event"]+=event;c["clean"]+=clean;c["exact_consensus"]+=event and y>=0;c["disputed"]+=not event and not clean
                ref.extend(PID[v] for v in p)
            assert ref
            out[u]=(part,sp,np.array(ref),gaps)
    assert len(out)==5000
    emit("INSERTION_SUPPORT",records=len(out),splits={k:dict(v) for k,v in audit.items()},scope="interior word gaps only; edge insertions and invalid annotations excluded, explicitly counted")
    return out

def feature(lp,w,ref,i,tid,blank):
    a,b=w[i-1],w[i]
    if min(a.sum(),b.sum())<.1:return None
    c1=np.cumsum(a/a.sum());c2=np.cumsum(b/b.sum())
    lo=max(0,int(np.searchsorted(c1,.05))-2);hi=min(len(lp),int(np.searchsorted(c2,.95))+3)
    if not 3<=hi-lo<=100:return None
    z=lp[lo:hi];left,right=tid[ref[i-1]],tid[ref[i]]
    base=ctc(z,[left,right],blank)
    if not np.isfinite(base):return None
    v=ctc_batch(z,[[left,j,right] for j in tid],blank)
    if not np.isfinite(v).any():return None
    order=np.argsort(-v,kind="stable");pred=int(order[0]);n=hi-lo
    q=(v-base)/n;rank=np.clip(np.where(np.isfinite(q),q,-60),-60,60)
    t1=float(np.sum(np.arange(len(a))*a)/a.sum());t2=float(np.sum(np.arange(len(b))*b)/b.sum())
    f=np.r_[rank,rank.max(),rank[order[0]]-rank[order[1]],np.clip((logsumexp(v)-base)/n,-60,60),n,t2-t1,a.sum(),b.sum(),np.exp(z[:,blank]).mean(),np.eye(39)[ref[i-1]],np.eye(39)[ref[i]]].astype("f")
    assert np.isfinite(f).all()
    return pred,float(rank.max()),f

def collect(path,man):
    torch.set_num_threads(2);folder=snapshot_download(MODEL,revision=REV,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True);v=json.load(open(folder+"/vocab.json"))
    ids={norm(k):j for k,j in v.items() if norm(k) in PID};assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]);blank=model.config.pad_token_id
    rows=[];seen=set();hashes={};audit=collections.Counter()
    with tarfile.open(path,"r|gz") as t:
        for m in t:
            if not m.isfile() or not m.name.lower().endswith(".wav"):continue
            u=PurePosixPath(m.name).stem
            if u not in man:continue
            assert u not in seen;seen.add(u);part,sp,ref,gaps=man[u];lp=w=None
            if 0<m.size<=4_000_000:
                with t.extractfile(m) as f:raw=f.read()
                h=hashlib.sha256(raw).hexdigest();assert h not in hashes or hashes[h]==part
                hashes[h]=part
                try:x,sr=sf.read(io.BytesIO(raw),dtype="float32")
                except Exception:x=np.zeros(0);sr=16000
                if x.ndim==1 and sr>0 and np.isfinite(x).all() and .2<=len(x)/sr<=20 and x.std()>1e-5:
                    if sr!=16000:
                        g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g).astype("f")
                    with torch.inference_mode():lp=model(ex(x,sampling_rate=16000,return_tensors="pt").input_values).logits[0].float().log_softmax(-1).numpy()
                    w=posterior(lp,tid[ref],blank)
            if w is None:audit[part+"_unavailable"]+=1
            for i,event,clean,y,fraction in gaps:
                z=feature(lp,w,ref,i,tid,blank) if w is not None else None
                rows.append((part,sp,event,clean,y,fraction,z))
            if len(seen)%500==0:emit("INSERTION_PROGRESS",records=len(seen),gaps=len(rows))
    assert seen==set(man)
    assert len(rows)==sum(len(r[3]) for r in man.values())
    emit("INSERTION_FEATURES",rows=len(rows),covered=sum(r[6] is not None for r in rows),audit=dict(audit))
    return rows

def train(rows):
    part=np.array([r[0] for r in rows]);S=np.array([r[1] for r in rows]);T=np.array([r[2] for r in rows],bool);C=np.array([r[3] for r in rows],bool);Y=np.array([r[4] for r in rows]);vote=np.array([r[5] for r in rows])
    f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")];assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    valid=np.array([r[6] is not None for r in rows]);ix=np.flatnonzero(valid);ff=f[valid[f]]
    Q=np.full(len(rows),-np.inf);P=np.full(len(rows),-1)
    for i in ix:P[i],Q[i],_=rows[i][6]
    arms={"ctc_max":Q}
    if T[ff].sum()>=20 and C[ff].sum()>=100:
        X=np.stack([rows[i][6][2] for i in ix]);fit=np.stack([rows[i][6][2] for i in ff])
        model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,l2_regularization=8,random_state=762)
        model.fit(fit,T[ff],sample_weight=np.where(T[ff],4.,np.where(C[ff],1.,.5)))
        q=np.full(len(rows),-np.inf);q[ix]=model.predict_proba(X)[:,1];arms["fit_only_gap_detector"]=q
    emit("INSERTION_IDENTITY",dev_events=int(T[d].sum()),dev_exact_consensus=int((T[d]&(Y[d]>=0)).sum()),dev_correct_candidate=int((T[d]&(Y[d]>=0)&(P[d]==Y[d])).sum()),dev_clean=int(C[d].sum()),dev_disputed=int((~T[d]&~C[d]).sum()))
    for arm,q in arms.items():
        for task,correct in (("detect",T),("exact_single_identity",T&(Y>=0)&(P==Y))):
            gate,front=choose(q[c],correct[c],T[c],C[c],S[c])
            # No positive support -> no acceptance; strict also requires recall.
            gm=stats(q[d],correct[d],T[d],C[d],S[d],gate[0]) if gate else None
            fm=stats(q[d],correct[d],T[d],C[d],S[d],front[0]) if front else None
            emit("INSERTION_RESULT",arm=arm,task=task,cal_events=int(T[c].sum()),dev_events=int(T[d].sum()),cal_gate=gate,dev_gate=gm,cal_frontier=front,dev_frontier=fm,point_targets_met=bool(gm and gm["precision"] is not None and gm["precision"]>=.95 and gm["recall"]>=.70 and gm["clean_far"]<=.002),release_eligible=False)
    emit("INSERTION_TERMINAL",scope="human five-rater majority insertion detection and exact single identity, within-word gaps only, reused Mandarin dev; ambiguous/multiple events remain in exact recall denominator; not independent acceptance",release_eligible=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    selftest();path=download(a.work)
    with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==ARCHIVE_SHA
    man=manifest(path);train(collect(path,man))
