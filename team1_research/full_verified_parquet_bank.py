"""Verified public SpeechOcean762 TRAIN copy: adult-only acoustic bank.
Frozen representations, 39 target-conditioned experts, crossfit fusion.
No private audio, row-level features or weights exported. Development only.
"""
import argparse,collections,hashlib,io,json,math,re
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,soundfile as sf,parselmouth,torch
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from learner_boundary_experts import PHONES,IDX,align
from physical_multiscale import all_features
TRAIN_SHA="b06fe00f49d2c02c7239677714c68502706e914e029bc01d8e8c6c52416326a7"
PIN="132c3327b3150dc081f14035e1d31adb6db5074a"
def norm(v):return re.sub("[012]$","",v.upper()) if isinstance(v,str) else ""
def labels(words):
    ref=[];obs=[]
    for w in words:
        p=w["phones"];g=w["phones-accuracy"]
        if len(p)!=len(g):return None
        ed=collections.defaultdict(list)
        for e in w.get("mispronunciations") or []:
            if type(e.get("index")) is int:ed[e["index"]].append(e)
        for j,(phone,grade) in enumerate(zip(p,g)):
            a=norm(phone);b=-1
            if a not in IDX:return None
            if isinstance(grade,(int,float)) and math.isfinite(grade):
                if 1.8<=grade<=2 and not ed[j]:b=IDX[a]
                elif 0<=grade<.5 and len(ed[j])==1:
                    e=ed[j][0];q=norm(e.get("pronounced-phone"))
                    if norm(e.get("canonical-phone"))==a and q in IDX and q!=a:b=IDX[q]
            ref.append(IDX[a]);obs.append(b)
    return (ref,obs) if 1<=len(ref)<=100 and any(t>=0 for t in obs) else None
def bank(path,work):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    assert h.hexdigest()==TRAIN_SHA,"unverified source"
    torch.set_num_threads(2)
    folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision=PIN,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    m=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    vocab=json.load(open(folder+"/vocab.json"));ids={}
    for p,i in vocab.items():
        q=norm(p)
        if q in IDX:
            assert q not in ids;ids[q]=i
    assert set(ids)==set(PHONES)
    tid=np.array([ids[p] for p in PHONES]);blank=m.config.pad_token_id
    stride=1;receptive=1
    for k,s in zip(m.config.conv_kernel,m.config.conv_stride):
        receptive+=(k-1)*stride;stride*=s
    seen=set();dup=set();files=[];audit=collections.Counter();buf=[]
    def flush():
        if not buf:return
        name=work/f"bank-{len(files):04d}.npz"
        np.savez(name,E=np.array([r[0] for r in buf],dtype=np.int16),Y=np.array([r[1] for r in buf],dtype=np.int16),S=np.array([r[2] for r in buf]),H=np.array([r[3] for r in buf]),A=np.stack([r[4] for r in buf]).astype("f"),B=np.stack([r[5] for r in buf]).astype("f"),C=np.stack([r[6] for r in buf]).astype("f"))
        files.append(name);buf.clear()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16,columns=["speaker","age","audio","words"]):
        for row in batch.to_pylist():
            audit["rows"]+=1
            if not isinstance(row["age"],(int,float)) or row["age"]<18:audit["nonadult_or_unknown"]+=1;continue
            audit["adult_rows"]+=1
            lab=labels(row["words"])
            if lab is None:audit["unusable_labels"]+=1;continue
            ref,truth=lab;blob=row["audio"]["bytes"];digest=hashlib.sha256(blob).hexdigest()
            if digest in seen:dup.add(digest);audit["duplicate_rows"]+=1;continue
            seen.add(digest)
            try:x,sr=sf.read(io.BytesIO(blob),dtype="float32")
            except Exception:audit["decode_fail"]+=1;continue
            if sr!=16000 or x.ndim!=1 or not 8000<=len(x)<=240000 or not np.isfinite(x).all() or x.std()<1e-4:audit["audio_gate"]+=1;continue
            with torch.inference_mode():
                o=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
            raw=o.logits[0].numpy();lp=o.logits[0].log_softmax(-1).numpy();hidden=o.hidden_states[-1][0].numpy()
            spans=align(lp,tid[np.array(ref)],blank)
            if spans is None:audit["align_fail"]+=1;continue
            snd=parselmouth.Sound(x,sampling_frequency=16000)
            pitch=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
            fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
            centers=(np.arange(len(lp))*stride+(receptive-1)/2)/16000
            n=0
            for j,(e,y) in enumerate(zip(ref,truth)):
                if y<0:audit["masked"]+=1;continue
                ss=spans[j];lo=max(0,centers[ss[0]]-stride/32000);hi=min(len(x)/16000,centers[ss[-1]]+stride/32000)
                if hi-lo<.012:audit["short_span"]+=1;continue
                ix=np.arange(max(0,ss[0]-1),min(len(lp),ss[-1]+2))
                a=np.r_[hidden[ix].mean(0),raw[ix][:,tid].mean(0),lp[ix][:,tid].mean(0),lp[ix,blank].mean(),np.log(hi-lo)]
                b=all_features(x,lo,hi,pitch,fm);c=raw[ix][:,tid].mean(0)
                if not np.isfinite(a).all() or not np.isfinite(c).all():audit["nonfinite"]+=1;continue
                buf.append((e,y,str(row["speaker"]),digest,a,b,c));n+=1
            if n:audit["usable_clips"]+=1
            if audit["adult_rows"]%32==0:flush()
            if audit["adult_rows"]%200==0:print("BANK_PROGRESS",json.dumps(dict(adults=audit["adult_rows"],usable=audit["usable_clips"])),flush=True)
    flush();assert files
    pieces=[]
    for file in files:
        with np.load(file,allow_pickle=False) as z:
            keep=~np.isin(z["H"],list(dup))
            pieces.append({k:z[k][keep] for k in ("E","Y","S","H","A","B","C")})
    d={k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
    assert len(d["E"])>1000
    print("BANK_AUDIT",json.dumps(dict(audit=audit,unique_used_clips=len(set(d["H"])),positions=len(d["E"]),known_substitutions=int((d["E"]!=d["Y"]).sum()),speakers=len(set(d["S"])),local_shards=len(files),duplicates_excluded=len(dup))),flush=True)
    return d
def pipe():
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.15,max_iter=200,solver="lbfgs"))
def fit_predict(d,fit,test):
    E,Y=d["E"],d["Y"];one=np.eye(39,dtype=np.float32)[E]
    aa=np.c_[d["A"],one];bb=d["B"]
    ma=pipe().fit(aa[fit],Y[fit]);pa=np.zeros((len(test),39));pa[:,ma.classes_]=ma.predict_proba(aa[test])
    pb=np.zeros_like(pa);support={}
    for k,p in enumerate(PHONES):
        ix=fit[E[fit]==k];tx=np.flatnonzero(E[test]==k)
        support[p]=dict(fit_clean=int((Y[ix]==k).sum()),fit_sub=int((Y[ix]!=k).sum()),fit_speakers=len(set(d["S"][ix])))
        pb[tx,k]=1.
        if (Y[ix]==k).sum()<20 or (Y[ix]!=k).sum()<8 or len(set(d["S"][ix][Y[ix]!=k]))<3 or not len(tx):continue
        labels,counts=np.unique(Y[ix],return_counts=True)
        allowed=labels[(counts>=3)|(labels==k)]
        ii=ix[np.isin(Y[ix],allowed)]
        if len(set(Y[ii]))<2:continue
        mb=pipe().fit(bb[ii],Y[ii]);pb[tx]=0
        pb[np.ix_(tx,mb.classes_)]=mb.predict_proba(bb[test[tx]])
    pc=softmax(d["C"][test],axis=1)
    return np.stack([pa,pb,pc],axis=1),support
def candidates(P,E,Y):
    X=[];target=[];pos=[];alt=[]
    for i,p in enumerate(P):
        e=int(E[i]);v=p.copy();v[:,e]=-1
        chosen=set(v.argmax(1))
        for k in sorted(chosen):
            if not np.any(p[:,k]>0):continue
            X.append(np.r_[p[:,k],p[:,e],p[:,k]-p[:,e],(v.argmax(1)==k).astype(float),np.eye(39)[e],np.eye(39)[k]])
            target.append(bool(Y[i]!=e and Y[i]==k));pos.append(i);alt.append(k)
    return np.asarray(X,dtype=np.float32),np.asarray(target),np.asarray(pos),np.asarray(alt)
def rank(prob,pos,alt,n):
    s=np.full(n,-1.);p=np.full(n,-1,dtype=int)
    for q,i,k in zip(prob,pos,alt):
        if q>s[i]:s[i]=q;p[i]=k
    return s,p
def alt_scores(p,e):
    z=p.copy();z[np.arange(len(e)),e]=-1
    pred=z.argmax(1);score=z.max(1);score[score<=0]=-1
    return score,pred
def report(name,cs,cp,ds,dp,E,Y,S,c,d):
    def measure(score,pred,idx,t):
        err=E[idx]!=Y[idx];a=(score>=t)&(pred>=0)&(pred!=E[idx])
        exact=a&err&(pred==Y[idx]);tp=int(exact.sum());fp=int(a.sum())-tp;fn=int(err.sum())-tp
        return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,clean_far=float((a&~err).sum()/max(1,(~err).sum())),alerts=int(a.sum()),true_speakers=len(set(S[idx][exact])))
    thresholds=np.unique(np.r_[np.linspace(0,1,201),np.quantile(cs,np.linspace(.5,1,201))]);best=None;front=None
    for t in thresholds:
        if t<0:continue
        m=measure(cs,cp,c,t);n=m["alerts"]
        if n and m["clean_far"]<=.002 and (front is None or m["tp"]>front[1]["tp"]):front=(float(t),m)
        if n<20 or m["true_speakers"]<3 or m["precision"]<.95 or m["clean_far"]>=.01:continue
        q=m["precision"];lo=(q+1.96**2/(2*n)-1.96*np.sqrt(q*(1-q)/n+1.96**2/(4*n*n)))/(1+1.96**2/n)
        if lo>=.8 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
    print("FULL_TRAIN_RESULT",json.dumps(dict(arm=name,threshold=best[0] if best else None,calibration=best[1] if best else None,development=measure(ds,dp,d,best[0] if best else np.inf),binary_ranking_ap=float(average_precision_score(E[d]!=Y[d],ds)),exact_candidate_ap=float(average_precision_score((E[d]!=Y[d])&(dp==Y[d]),ds)),frontier=measure(ds,dp,d,front[0]) if front else None,release_approved=False)),flush=True)
def train(d):
    E,Y,S=d["E"],d["Y"],d["S"]
    order=sorted(set(S),key=lambda s:hashlib.sha256(("partial-v1:"+s).encode()).digest());n=len(order)
    groups=[order[:int(.6*n)],order[int(.6*n):int(.8*n)],order[int(.8*n):]]
    f,c,v=[np.flatnonzero(np.isin(S,g)) for g in groups]
    assert all((E[i]!=Y[i]).sum()>=20 for i in (f,c,v)) and not(set(S[f])&set(S[c]) or set(S[f])&set(S[v]) or set(S[c])&set(S[v]))
    print("FULL_TRAIN_SPLIT",json.dumps(dict(positions=list(map(len,(f,c,v))),errors=[int((E[i]!=Y[i]).sum()) for i in (f,c,v)],speakers=list(map(len,groups)),scope="reused public train development only; official test excluded")),flush=True)
    P,support=fit_predict(d,f,np.r_[c,v]);print("FULL_EXPERT_SUPPORT",json.dumps(support),flush=True)
    for j,name in enumerate(["A_frozen_HuBERT_conditioned","B_39_target_conditioned","shared_encoder_logit_GOP"]):
        cs,cp=alt_scores(P[:len(c),j],E[c]);ds,dp=alt_scores(P[len(c):,j],E[v])
        report(name,cs,cp,ds,dp,E,Y,S,c,v)
    oof=np.zeros((len(f),3,39))
    for a,b in GroupKFold(n_splits=3).split(f,groups=S[f]):
        oof[b],_=fit_predict(d,f[a],f[b])
    x,y,_,_=candidates(oof,E[f],Y[f]);xc,_,pc,ac=candidates(P[:len(c)],E[c],Y[c]);xd,_,pd,ad=candidates(P[len(c):],E[v],Y[v])
    assert len(set(y))==2 and len(xc) and len(xd)
    for name,model in [("fusion_logistic",LogisticRegression(C=.2,class_weight="balanced",max_iter=200)),("fusion_hgb",HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=762))]:
        model.fit(x,y,sample_weight=np.where(y,4.,1.))
        cs,cp=rank(model.predict_proba(xc)[:,1],pc,ac,len(c));ds,dp=rank(model.predict_proba(xd)[:,1],pd,ad,len(v))
        report(name,cs,cp,ds,dp,E,Y,S,c,v)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parquet",type=Path,required=True);p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    train(bank(a.parquet,a.work))
