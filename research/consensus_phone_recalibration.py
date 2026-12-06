"""Public research only: recalibrate phone emissions using actual expert
transcriptions rather than canonical prompts. No private data or releases.
All selection and evaluation stay inside the official training partition.
"""
import collections,hashlib,io,json,pathlib,re,sys,urllib.request,wave,concurrent.futures
import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import onnxruntime as ort
from huggingface_hub import hf_hub_download
sys.path.insert(0,str(pathlib.Path(__file__).parent/"speechdata"))
from segment_audio import quality
from reference_phones import convert
from validate_private_phoneme_manifest import edits
REV="613968e3b0b789fc33936fb5eba1973176ba7d11"
MODEL="f151e16df4b8fa10650c03eb8908a3a0dddc8936171be23adce72f5ef059fb0e"
BLANK=41
def log(msg,x):print(msg,json.dumps(x),flush=True)
def get(p):
    for host in ("https://raw.githubusercontent.com/jimbozhang/speechocean762/"+REV+"/",
                 "https://cdn.jsdelivr.net/gh/jimbozhang/speechocean762@"+REV+"/"):
        try:
            with urllib.request.urlopen(host+p,timeout=25) as f:return f.read()
        except Exception:pass
    raise RuntimeError("Public corpus fetch failed")
def mapping(p):return dict(l.split(maxsplit=1) for l in get(p).decode().splitlines() if l.strip())
def norm(s):return s.replace("ː","").replace("ɡ","g").replace("ɹ","r").replace("ʧ","tʃ").replace("ʤ","dʒ")
def tokens(s):return s.split() if isinstance(s,str) else s
def posterior(lp,seq):
    states=np.full(2*len(seq)+1,BLANK,dtype=int);states[1::2]=seq
    T,N=len(lp),len(states)
    if T<len(seq)+sum(a==b for a,b in zip(seq,seq[1:])):return None
    skip=np.zeros(N,dtype=bool);skip[2:]=(states[2:]!=BLANK)&(states[2:]!=states[:-2])
    A=np.full((T,N),-np.inf);A[0,0]=lp[0,BLANK];A[0,1]=lp[0,states[1]]
    for t in range(1,T):
        v=A[t-1]
        A[t]=lp[t,states]+np.logaddexp(np.logaddexp(v,np.r_[-np.inf,v[:-1]]),np.where(skip,np.r_[-np.inf,-np.inf,v[:-2]],-np.inf))
    B=np.full_like(A,-np.inf);B[-1,-2:]=0
    for t in range(T-2,-1,-1):
        v=B[t+1]+lp[t+1,states]
        B[t]=np.logaddexp(np.logaddexp(v,np.r_[v[1:],-np.inf]),np.r_[np.where(skip[2:],v[2:],-np.inf),-np.inf,-np.inf])
    z=np.logaddexp(A[-1,-1],A[-1,-2])
    if not np.isfinite(z):return None
    p=np.exp(A+B-z);assert np.allclose(p.sum(1),1,atol=1e-5)
    out=np.zeros_like(lp)
    for k,c in enumerate(states):out[:,c]+=p[:,k]
    return out
def features(lp):
    # Local context uses no canonical or actual phone identity.
    a=np.clip(lp,-25,0); padded=np.pad(a,((2,2),(0,0)),mode="edge")
    return np.concatenate([padded[i:i+len(a)] for i in range(5)],axis=1)
def decode(lp,known):
    path=lp.argmax(1);out=[]
    for i,v in enumerate(path):
        v=int(v)
        if i and v==path[i-1]:continue
        if v==BLANK:continue
        if v not in known:return None
        out.append(v)
    return out or None
def measure(rows,model,blend,known):
    counts=collections.Counter();kind=collections.defaultdict(collections.Counter)
    for sp,ref,truth,lp in rows:
        z=lp
        if model is not None and blend:
            pred=np.maximum(model.predict_proba(features(lp)),1e-12)
            cls=model[-1].classes_
            # Keep original unsupported competitors. Preserve total mass of
            # trained classes; do not turn unknowns into expected phones.
            z=lp.copy();old=lp[:,cls];mass=logsumexp(old,axis=1,keepdims=True)
            mixed=(1-blend)*np.exp(old-mass)+blend*pred
            z[:,cls]=mass+np.log(np.maximum(mixed,1e-15))
        out=decode(z,known)
        d,gold,possible=edits(ref,truth)
        counts["rows"]+=1;counts["actual_phones"]+=len(truth)
        counts["gold_exact"]+=len(gold);counts["ambiguous_gold"]+=len(possible-gold)
        counts["clean"]+=int(d==0)
        for ev in gold:kind[ev[0]]["gold"]+=1
        if out is None:
            counts["abstain"]+=1;counts["per_edits"]+=len(truth);continue
        counts["decoded"]+=1;counts["per_edits"]+=edits(truth,out)[0]
        _,proposed,proposed_possible=edits(ref,out)
        counts["ambiguous_prediction"]+=len(proposed_possible-proposed)
        counts["clean_alert"]+=int(d==0 and bool(proposed))
        for ev in proposed:
            if ev in possible and ev not in gold:counts["unscored_ambiguous"]+=1;continue
            k=kind[ev[0]]
            k["alerts"]+=1;k["true"]+=int(ev in gold)
    true=sum(k["true"] for k in kind.values());alerts=sum(k["alerts"] for k in kind.values())
    return dict(**counts,precision=true/max(1,alerts),recall=true/max(1,counts["gold_exact"]),
        effective_per=counts["per_edits"]/max(1,counts["actual_phones"]),true=true,alerts=alerts,
        by_kind={k:dict(v) for k,v in kind.items()})
def main():
    train=mapping("train/utt2spk");official_test=mapping("test/utt2spk")
    assert not set(train.values())&set(official_test.values())
    age=mapping("train/spk2age");paths=mapping("train/wav.scp")
    scores=json.loads(get("resource/scores.json"));details=json.loads(get("resource/scores-detail.json"))
    vocab_path=hf_hub_download("vitouphy/wav2vec2-xls-r-300m-timit-phoneme","vocab.json",revision="bef918530717a49a4c5cf20bc4e364e885cb6a5b")
    vocab=json.loads(pathlib.Path(vocab_path).read_text());assert vocab["[PAD]"]==BLANK and set(vocab.values())==set(range(42))
    from reference_phones import IPA
    allowed={norm(p) for p in IPA.values()}|{"ə","ɚ"}
    by=collections.defaultdict(list)
    for p,i in vocab.items():
        if norm(p) in allowed:by[norm(p)].append(i)
    phone={p:v[0] for p,v in by.items() if len(v)==1};known=set(phone.values())
    sep=[i for p,i in vocab.items() if p in (" ","|") and i!=BLANK]
    path=pathlib.Path(hf_hub_download("kita0811/eigo-phoneme-lite","onnx/model_q4.onnx",revision="64127cf26a0e7a731bd2db09e01eb2dded33a7ab"))
    with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==MODEL
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
    # The Q4 vocabulary lacks some stressed vowel classes. Evaluate a
    # deliberately reduced, stress-neutral inventory, not those contrasts.
    def seq(values):
        out=[]
        for p in values:
            base=re.sub(r"[012]$","",p)
            if base not in IPA:raise ValueError("unsupported phone")
            label=norm(IPA[base])
            if base=="AH" and "ə" in phone:label="ə"
            if base=="ER" and "ɚ" in phone:label="ɚ"
            out.append(phone[label])
        return out
    pools=collections.defaultdict(list);skip=collections.Counter();groups={}
    for uid,sp in train.items():
        try:
            if float(age[sp])<18 or uid not in paths:continue
            words=scores[uid]["words"];dw=details[uid]["words"]
            if not words or len(words)!=len(dw):continue
            ref=[];actual=[]
            for w,d in zip(words,dw):
                r=tokens(w["phones"])
                if w["text"]!=d["text"] or r!=tokens(d["ref-phones"]):raise ValueError("reference mismatch")
                votes=d["phones"]
                if not isinstance(votes,list) or len(votes)!=5:raise ValueError("votes")
                p,n=collections.Counter(tuple(tokens(v)) for v in votes).most_common(1)[0]
                if n<4 or not p:raise ValueError("consensus")
                ref+=seq(r);actual+=seq(p)
            if not 0<len(ref)<=120 or not 0<len(actual)<=120:continue
        except (KeyError,ValueError,TypeError):skip["unsupported_or_no_consensus"]+=1;continue
        v=int(hashlib.sha256(("consensus-cal-v1:"+sp).encode()).hexdigest(),16)%100
        split="fit" if v<65 else "selection" if v<82 else "holdout"
        groups[sp]=split;pools[split].append((uid,sp,ref,actual))
    # Select recordings without using model outputs, balance true edits and
    # clean controls; preserve speaker grouping.
    selected={}
    for split,cap in (("fit",320),("selection",100),("holdout",100)):
        used=collections.Counter();out=[]
        for want_error in (True,False):
            n=0
            for row in sorted(pools[split],key=lambda r:hashlib.sha256(("row-v1:"+r[0]).encode()).hexdigest()):
                uid,sp,r,a=row
                if (r!=a)!=want_error or used[sp]>=10:continue
                out.append(row);used[sp]+=1;n+=1
                if n>=cap//2:break
        selected[split]=out
    log("CONSENSUS_SELECTED",{k:dict(rows=len(v),speakers=len(set(r[1] for r in v)),edits=sum(r[2]!=r[3] for r in v)) for k,v in selected.items()})
    def extract(row):
        uid,sp,ref,truth=row
        raw=paths[uid].strip().removeprefix("../").removeprefix("./")
        pat=r"WAVE/SPEAKER[0-9]+/[0-9]+[.][Ww][Aa][Vv]"
        if not re.fullmatch(pat,raw):raw="WAVE/SPEAKER"+sp+"/"+uid+".WAV"
        if not re.fullmatch(pat,raw):return None
        try:
            with wave.open(io.BytesIO(get(raw)),"rb") as f:
                if f.getnchannels()!=1 or f.getsampwidth()!=2 or f.getframerate()!=16000 or not 5600<=f.getnframes()<=128000:return None
                pcm=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").copy()
            if quality(pcm.tolist(),16000)["status"]!="review":return None
        except Exception:return None
        x=pcm.astype(np.float32)/32768.;x=((x-x.mean())/np.sqrt(x.var()+1e-7))[None,:]
        feed={}
        for i in sess.get_inputs():
            if i.name=="input_values":feed[i.name]=x
            elif i.name=="attention_mask":feed[i.name]=np.ones(x.shape,dtype=np.int64 if i.type=="tensor(int64)" else np.int32)
            else:raise ValueError("unexpected input")
        logits=sess.run(None,feed)[0][0].astype(np.float64)
        assert logits.ndim==2 and logits.shape[1]==44 and np.isfinite(logits).all()
        if sep:
            logits[:,BLANK]=logsumexp(logits[:,[BLANK,*sep]],axis=1);logits[:,sep]=-1e30
        return sp,ref,truth,logits-logsumexp(logits,axis=1,keepdims=True)
    rows={}
    for split,items in selected.items():
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            rows[split]=[r for r in ex.map(extract,items) if r is not None]
        log("CONSENSUS_FEATURES",dict(split=split,rows=len(rows[split]),speakers=len({r[0] for r in rows[split]})))
    assert all(len(rows[k])>=20 and len({r[0] for r in rows[k]})>=5 for k in rows),"insufficient disjoint expert data"
    assert all(not {r[0] for r in rows[a]}&{r[0] for r in rows[b]} for a,b in (("fit","selection"),("fit","holdout"),("selection","holdout")))
    X=[];Y=[];W=[]
    for sp,ref,actual,lp in rows["fit"]:
        p=posterior(lp,actual)
        if p is None:continue
        y=p.argmax(1);confidence=p.max(1);mask=confidence>=.8
        X.extend(features(lp)[mask]);Y.extend(y[mask]);W.extend(confidence[mask]/max(1,mask.sum()))
    X=np.asarray(X);Y=np.asarray(Y);W=np.asarray(W)
    assert len(X)>=500 and len(set(Y))>=15
    log("CONSENSUS_TRAIN",dict(frames=len(X),classes=len(set(Y))))
    candidates=[]
    for c in (.01,.1,1.):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=300,random_state=762))
        m.fit(X,Y,logisticregression__sample_weight=W*len(W)/W.sum())
        for blend in (.15,.35,.65):
            q=measure(rows["selection"],m,blend,known)
            # Optimize actual transcription error on selection only.
            candidates.append((q["effective_per"],c,blend,m,q))
    base=measure(rows["selection"],None,0,known)
    winner=min(candidates,key=lambda a:a[0])
    per,c,blend,m,v=winner
    if per>=base["effective_per"]:m=None;blend=0;v=base
    result=dict(selection_baseline=base,selection_chosen=v,C=c,blend=blend,
        holdout_baseline=measure(rows["holdout"],None,0,known),
        holdout_chosen=measure(rows["holdout"],m,blend,known),release_approved=False,
        limitation="Internal speaker-disjoint SpeechOcean train-only development; reduced stress-neutral AH and ER classes only; other unsupported sequences excluded; no Turkish L1 or clinical pronunciation claim; no learned deployment threshold. Gold is conservative expert consensus.")
    log("CONSENSUS_RECALIBRATION_RESULT",result)
if __name__=="__main__":main()
