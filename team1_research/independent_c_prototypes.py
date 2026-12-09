"""Independent C representation: OpenPronounce Wav2Vec2 vs HuBERT.
OpenPronounce AGPL-3.0 research comparison, no redistribution or app activation.
L2-ARCTIC NC research; fit-only prototypes/nearest examples and held speakers.
No raw samples, embeddings, or trained models published.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import HfApi,snapshot_download
from learner_boundary_experts import PHONES,SPLIT,parse,acquire
from ctc_event_hard_negatives import select,metrics

def load(repo,revision):
    folder=snapshot_download(repo,revision=revision,allow_patterns=["config.json","model.safetensors","preprocessor_config.json","vocab.json","tokenizer_config.json"])
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    m=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    stride=1;rec=1
    for k,s in zip(m.config.conv_kernel,m.config.conv_stride):rec+=(k-1)*stride;stride*=s
    return ex,m,stride,rec
def collect(root,cap):
    torch.set_num_threads(2)
    repo="OpenPronounce/wav2vec2-base-phones-en";info=HfApi().model_info(repo)
    # Freeze resolved revision before download; exact revision printed.
    assert info.sha and info.card_data and info.card_data.to_dict().get("license") in ("agpl-3.0","agpl-3.0-or-later")
    print("C_SOURCE",json.dumps(dict(revision=info.sha,license="AGPL-3.0 research comparison only")),flush=True)
    models=[load("Peacockery/hubert-base-phoneme-en","132c3327b3150dc081f14035e1d31adb6db5074a"),load(repo,info.sha)]
    clips=acquire(root,cap);rows=[];seen={};audit=collections.Counter()
    for i,(g,a,w,sp) in enumerate(clips):
        gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"];auto=parse(a.read_text(encoding="utf-8-sig"))
        if [r[0] for r in gold]!=[r[0] for r in auto]:audit["mismatch"]+=1;continue
        h=hashlib.sha256(w.read_bytes()).digest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[h]=sp;sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:continue
        x=x.astype("f")/32768
        if sr!=16000:x=resample_poly(x,16000,sr)
        if not .5<=len(x)/16000<=15:continue
        banks=[]
        for ex,m,st,rc in models:
            with torch.inference_mode():o=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
            mid=o.hidden_states[len(o.hidden_states)//2][0].numpy();last=o.hidden_states[-1][0].numpy()
            centers=(np.arange(len(mid))*st+(rc-1)/2)/16000
            banks.append((centers,mid,last))
        for r,t in zip(gold,auto):
            _,e,y,k,lo,hi=r;al,ah=t[4:]
            if k not in ("none","substitution") or min(e,y)<0:continue
            # Use gold only in fit; same automatic windows for all held arms.
            l,u=(lo,hi) if SPLIT[sp]=="fit" else (al,ah)
            if not(0<=l<u<=len(x)/16000+.0001 and u-l>=.02):continue
            z=[]
            for centers,mid,last in banks:
                ix=np.flatnonzero((centers>=l)&(centers<u))
                if not len(ix):ix=np.array([np.argmin(abs(centers-(l+u)/2))])
                z.extend([mid[ix].mean(0),last[ix].mean(0)])
            rows.append((e,y,sp,*z))
        if (i+1)%48==0:print("C_PROGRESS",i+1,len(rows),flush=True)
    E=np.array([r[0] for r in rows]);Y=np.array([r[1] for r in rows]);S=np.array([r[2] for r in rows]);Z=[np.stack([r[j] for r in rows]) for j in range(3,7)]
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert all((E[i]!=Y[i]).sum()>=20 for i in (f,c,d))
    print("C_BANK",json.dumps(dict(positions=list(map(len,(f,c,d))),errors=[int((E[i]!=Y[i]).sum()) for i in (f,c,d)],speakers=[len(set(S[i])) for i in (f,c,d)],audit=audit,scope="reused L2 development only")),flush=True)
    return E,Y,S,Z,f,c,d
def predict(z,E,Y,f,t,mode):
    sc=StandardScaler().fit(z[f]);X=normalize(sc.transform(z[f]).clip(-10,10));T=normalize(sc.transform(z[t]).clip(-10,10))
    rng=np.random.default_rng(762)
    if mode=="prototype":
        probs=np.zeros((len(t),39))
        for p in range(39):
            ix=np.flatnonzero(Y[f]==p)
            if len(ix)>=5:probs[:,p]=T@normalize(X[ix].mean(0,keepdims=True))[0]
            else:probs[:,p]=-1
        # Cosine competition margins, temperature fixed in advance.
        from scipy.special import softmax
        return softmax(probs*12,axis=1)
    if mode=="knn":
        ix=np.concatenate([rng.choice(np.flatnonzero(Y[f]==k),min(150,(Y[f]==k).sum()),replace=False) for k in range(39)])
        m=KNeighborsClassifier(n_neighbors=9,metric="cosine",algorithm="brute",weights="distance",n_jobs=1).fit(X[ix],Y[f[ix]])
        p=np.zeros((len(t),39));p[:,m.classes_]=m.predict_proba(T);return p
    m=LogisticRegression(C=8,max_iter=200).fit(np.c_[X,np.eye(39)[E[f]]],Y[f])
    p=np.zeros((len(t),39));p[:,m.classes_]=m.predict_proba(np.c_[T,np.eye(39)[E[t]]]);return p
def evaluate(name,p,E,Y,S,c,d):
    t=np.r_[c,d];v=p.copy();v[np.arange(len(t)),E[t]]=-1
    score=v.max(1);pred=v.argmax(1);score[score<=0]=-1
    cs,ds=np.split(score,[len(c)]);cp,dp=np.split(pred,[len(c)])
    tc=E[c]!=Y[c];td=E[d]!=Y[d];ec=tc&(cp==Y[c]);ed=td&(dp==Y[d])
    gate,front=select(cs,ec,tc,S[c])
    print("C_RESULT",json.dumps(dict(arm=name,threshold=gate[0] if gate else None,development=metrics(ds,ed,td,S[d],gate[0] if gate else np.inf),frontier=metrics(ds,ed,td,S[d],front[0]) if front else None,binary_AP=float(average_precision_score(td,ds)),exact_AP=float(average_precision_score(ed,ds)) if ed.any() else None,release_approved=False)),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=20);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    E,Y,S,Z,f,c,d=collect(a.work,a.cap);t=np.r_[c,d];P={}
    for j,name in enumerate(("hubert_mid","hubert_last","independent_w2v_mid","independent_w2v_last")):
        for mode in ("prototype","knn","conditional"):
            p=predict(Z[j],E,Y,f,t,mode);P[(j,mode)]=p;evaluate(name+"_"+mode,p,E,Y,S,c,d)
    for mode in ("prototype","knn","conditional"):
        a=P[(1,mode)];b=P[(3,mode)];pa=a[len(c):].argmax(1)!=Y[d];pb=b[len(c):].argmax(1)!=Y[d]
        rho=float(np.corrcoef(pa.astype(float),pb.astype(float))[0,1]) if pa.std() and pb.std() else None
        print("C_DEPENDENCE",json.dumps(dict(mode=mode,error_correlation=rho)),flush=True)
        evaluate("independent_pair_mean_"+mode,(a+b)/2,E,Y,S,c,d)
if __name__=="__main__":main()
