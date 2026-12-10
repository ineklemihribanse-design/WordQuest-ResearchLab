"""Frozen representation comparison (A probe and C retrieval).
Research-only L2-ARCTIC, automatic phone spans. Not free sequence decoding
and not a reproduction of PER-MDD. No per-record outputs or weights.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch,faiss
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from transformers import AutoFeatureExtractor,AutoModel
from huggingface_hub import HfApi
from learner_boundary_experts import acquire,parse,SPLIT,PHONES
from decisionlab_score_audit import choose,stats

MODELS={"hubert":"facebook/hubert-base-ls960","wavlm":"microsoft/wavlm-base-plus"}
def emit(tag,**data):print(tag,json.dumps(data,allow_nan=False),flush=True)
def acquire_model(name):
    repo=MODELS[name];info=HfApi(token=False).model_info(repo)
    assert info.sha and info.card_data
    lic=info.card_data.to_dict().get("license")
    license_source="model card metadata"
    if name=="wavlm" and lic is None:
        # Official model card explicitly links UniSpeech CC-BY-SA 3.0.
        # Research-only comparisons; do not redistribute models or derivatives.
        lic="cc-by-sa-3.0"
        license_source="https://huggingface.co/microsoft/wavlm-base-plus#license -> https://github.com/microsoft/UniSpeech/blob/main/LICENSE"
    if lic not in ("apache-2.0","mit","cc-by-4.0","cc-by-sa-3.0"):raise ValueError("Review model license before continuing: "+str(lic))
    files={v.rfilename for v in info.siblings}
    safe="model.safetensors" in files or "model.safetensors.index.json" in files
    if not safe:
        # Official allowlisted repository only; torch 2.7.1 with restricted
        # weights-only deserialization, never custom remote code.
        assert "pytorch_model.bin" in files and torch.__version__.startswith("2.7.1")
    ex=AutoFeatureExtractor.from_pretrained(repo,revision=info.sha,trust_remote_code=False)
    m=AutoModel.from_pretrained(repo,revision=info.sha,trust_remote_code=False,use_safetensors=safe,weights_only=True).eval()
    emit("ENCODER_LOAD",license_source=license_source,format="safetensors" if safe else "official weights_only bin",research_only=True)
    stride,rf=1,1
    for k,s in zip(m.config.conv_kernel,m.config.conv_stride):
        rf+=(k-1)*stride;stride*=s
    emit("ENCODER_SOURCE",repo=repo,revision=info.sha,license=lic,stride=stride,receptive_field=rf)
    return ex,m,stride,rf

def collect(work,name,cap):
    ex,m,st,rf=acquire_model(name)
    rows=[];seen={};used=0
    for i,(g,a,w,sp) in enumerate(acquire(work,cap)):
        gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"]
        auto=parse(a.read_text(encoding="utf-8-sig"))
        if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:continue
        digest=hashlib.sha256(w.read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest]!=sp:raise ValueError("cross-speaker duplicate")
            continue
        seen[digest]=sp
        sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:continue
        x=x.astype("f")/32768.
        if sr!=16000:x=resample_poly(x,16000,sr).astype("f")
        dur=len(x)/16000
        if not .5<=dur<=15 or not np.isfinite(x).all():continue
        pairs=[(r,t) for r,t in zip(gold,auto) if min(r[1:3])>=0 and r[3] in ("none","substitution") and 0<=t[4]<t[5]<=dur+.0001 and t[5]-t[4]>=.02]
        if not pairs:continue
        with torch.inference_mode():o=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
        hs=o.hidden_states
        b=[hs[j][0].cpu().numpy() for j in (len(hs)//3,2*len(hs)//3,len(hs)-1)]
        centers=(np.arange(len(b[0]))*st+(rf-1)/2)/16000
        for r,t in pairs:
            lo,hi=t[4:6];ix=np.flatnonzero((centers>=lo)&(centers<hi))
            if not len(ix):ix=np.array([np.argmin(abs(centers-(lo+hi)/2))])
            rows.append((r[1],r[2],sp,*[h[ix].mean(0).astype("f") for h in b]))
        used+=1
        if (i+1)%96==0:emit("ENCODER_PROGRESS",model=name,clips=i+1,rows=len(rows))
    assert rows
    E,Y,S=[np.array([r[j] for r in rows]) for j in range(3)]
    X=[np.stack([r[j] for r in rows]) for j in (3,4,5)]
    part=np.array([SPLIT[s] for s in S]);parts=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert all(not set(S[a])&set(S[b]) for a,b in ((parts[0],parts[1]),(parts[0],parts[2]),(parts[1],parts[2])))
    emit("ENCODER_BANK",model=name,used_clips=used,positions=[len(i) for i in parts],speakers=[len(set(S[i])) for i in parts])
    return E,Y,S,X,parts

def assess(name,p,E,Y,S,c,d):
    h=np.r_[c,d];assert p.shape==(len(h),39) and np.isfinite(p).all()
    q=p.copy();q[np.arange(len(h)),E[h]]=0
    alt=q.argmax(1);score=q.max(1);err=1-p[np.arange(len(h)),E[h]]
    exact=(E[h]!=Y[h])&(alt==Y[h]);event=E!=Y;clean=~event
    emit("ENCODER_IDENTITY",arm=name,dev_balanced_accuracy=float(balanced_accuracy_score(Y[d],p[len(c):].argmax(1))),
         dev_alternate_top1=int(exact[len(c):].sum()),dev_errors=int(event[d].sum()))
    for task,z,t in (("exact",score,exact),("detection",err,event[h])):
        for far in (.002,.01):
            gate,front=choose(z[:len(c)],t[:len(c)],event[c],clean[c],S[c],goal=.90,far=far)
            emit("ENCODER_RESULT",arm=name,task=task,far_target=far,cal_gate=gate[1] if gate else None,
              dev=stats(z[len(c):],t[len(c):],event[d],clean[d],S[d],gate[0] if gate else np.inf),
              frontier_dev=stats(z[len(c):],t[len(c):],event[d],clean[d],S[d],front[0]) if front else None,release_approved=False)

def retrieval(X,Y,f,h):
    sc=StandardScaler().fit(X[f]);a=np.ascontiguousarray(normalize(sc.transform(X[f]).clip(-10,10)),dtype="f")
    b=np.ascontiguousarray(normalize(sc.transform(X[h]).clip(-10,10)),dtype="f")
    nearest=np.full((len(h),39),-1e6,dtype="f");proto=nearest.copy()
    for k in range(39):
        r=np.ascontiguousarray(a[Y[f]==k])
        if not len(r):continue
        idx=faiss.IndexFlatIP(a.shape[1]);idx.add(r)
        q,_=idx.search(b,min(7,len(r)));nearest[:,k]=q.mean(1)
        p=normalize(r.mean(0,keepdims=True))[0];proto[:,k]=b@p
    return softmax(12*nearest,axis=1),softmax(12*proto,axis=1)

def selftest():
    x=np.eye(3,dtype="f");y=np.arange(3);a,b=retrieval(x,y,np.arange(3),np.arange(3))
    assert a.shape==(3,39) and a.argmax(1).tolist()==[0,1,2] and np.allclose(a.sum(1),1)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);ap.add_argument("--model",choices=MODELS,required=True);ap.add_argument("--cap",type=int,default=36);a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);faiss.omp_set_num_threads(2);selftest()
    E,Y,S,XX,(f,c,d)=collect(a.work,a.model,a.cap);h=np.r_[c,d]
    for k,X in zip(("early","middle","late"),XX):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300,random_state=762)).fit(X[f],Y[f])
        p=np.zeros((len(h),39));p[:,m.classes_]=m.predict_proba(X[h])
        assess(a.model+"_"+k+"_obs_probe",p,E,Y,S,c,d)
        n,p=retrieval(X,Y,f,h)
        assess(a.model+"_"+k+"_knn",n,E,Y,S,c,d)
        assess(a.model+"_"+k+"_prototype",p,E,Y,S,c,d)
    emit("ENCODER_COMPLETE",scope="frozen probes/retrieval with automatic spans; development only",release_approved=False)
