"""Full adult SpeechOcean762 TRAIN stress-rubric research.
Uses known dictionary stress as a prompt, not as observed syllable truth.
No individual records or weights exported; official test untouched.
"""
import argparse,collections,hashlib,io,json,re
from pathlib import Path
import numpy as np,torch,parselmouth,pyarrow.parquet as pq,soundfile as sf
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from learner_boundary_experts import IDX,PHONES,align
from ctc_posterior_edits import posterior
PIN="132c3327b3150dc081f14035e1d31adb6db5074a"
SHA="b06fe00f49d2c02c7239677714c68502706e914e029bc01d8e8c6c52416326a7"
V=set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
def norm(p):return re.sub("[012]$","",p.upper())
def labels(ws):
    ref=[];words=[]
    for w in ws:
        ps=w["phones"];begin=len(ref)
        if not ps or any(norm(p) not in IDX for p in ps):return None
        ref.extend(norm(p) for p in ps)
        v=[(begin+i,int(p[-1])) for i,p in enumerate(ps) if norm(p) in V and p[-1] in "012"]
        y=w.get("stress")
        if 2<=len(v)<=8 and sum(s==1 for _,s in v)==1 and isinstance(y,(int,float)) and 0<=y<=10:
            words.append((v,float(y),begin,len(ref)))
    return (ref,words) if words and len(ref)<=100 else None
def finite_stat(a,fn=np.median):
    a=np.asarray(a);a=a[np.isfinite(a)]
    return float(fn(a)) if len(a) else np.nan
def relative(z,stress):
    primary=np.flatnonzero(stress==1)[0];other=z[stress!=1]
    dif=z[primary]-np.array([finite_stat(v) for v in other.T])
    ran=np.array([finite_stat(v,np.ptp) if np.isfinite(v).sum()>1 else np.nan for v in z.T])
    return np.r_[dif,ran]
def bank(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    assert h.hexdigest()==SHA
    folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision=PIN,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    m=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    vocab=json.load(open(folder+"/vocab.json"));ids={norm(p):i for p,i in vocab.items() if norm(p) in IDX}
    assert set(ids)==set(PHONES)
    stride=1;rec=1;blank=m.config.pad_token_id
    for k,s in zip(m.config.conv_kernel,m.config.conv_stride):rec+=(k-1)*stride;stride*=s
    X=[];Y=[];S=[];H=[];audit=collections.Counter();seen=set();dups=set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16,columns=["speaker","age","audio","words"]):
        for row in batch.to_pylist():
            audit["rows"]+=1
            if not isinstance(row["age"],(int,float)) or row["age"]<18:continue
            audit["adults"]+=1
            lab=labels(row["words"])
            if lab is None:audit["no_supported_word"]+=1;continue
            ref,words=lab
            blob=row["audio"]["bytes"];digest=hashlib.sha256(blob).hexdigest()
            if digest in seen:dups.add(digest);continue
            seen.add(digest)
            x,sr=sf.read(io.BytesIO(blob),dtype="float32")
            if sr!=16000 or x.ndim!=1 or not 8000<=len(x)<=240000 or not np.isfinite(x).all() or x.std()<1e-4:audit["audio_gate"]+=1;continue
            with torch.inference_mode():
                lp=m(**ex(x,sampling_rate=16000,return_tensors="pt")).logits[0].log_softmax(-1).numpy()
            token=[ids[p] for p in ref]
            spans=align(lp,token,blank);pos=posterior(lp,token,blank)
            if spans is None or pos is None:audit["align_gate"]+=1;continue
            _,post=pos;centers=(np.arange(len(lp))*stride+(rec-1)/2)/16000
            snd=parselmouth.Sound(x,sampling_frequency=16000)
            pitch=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
            times=pitch.xs();hz=pitch.selected_array["frequency"]
            fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
            valid_hz=hz[(hz>=60)&(hz<=450)]
            med_hz=np.median(valid_hz) if len(valid_hz) else np.nan
            rms=np.array([np.sqrt(np.mean(x[max(0,int(t*16000)-160):min(len(x),int(t*16000)+160)]**2)) for t in centers])
            rms_db=20*np.log10(np.maximum(rms,1e-6))
            for vowels,y,begin,end in words:
                zv=[];zp=[];ss=[];ident=[]
                for j,st in vowels:
                    frame=spans[j];lo=max(0,centers[frame[0]]-stride/32000);hi=min(len(x)/16000,centers[frame[-1]]+stride/32000)
                    h=hz[(times>=lo)&(times<hi)&(hz>=60)&(hz<=450)]
                    z1=[np.log(max(hi-lo,.001)),float(np.mean(rms_db[frame])),12*np.log2(np.median(h)/med_hz) if len(h) and np.isfinite(med_hz) else np.nan]
                    w=post[:,2*j+1];q=w/max(w.sum(),1e-9);mid=float(np.dot(centers,q))
                    # Posterior center and duration provide soft alternative to hard CTC window.
                    phz=pitch.get_value_at_time(mid)
                    fv=[fm.get_value_at_time(i,mid) for i in (1,2,3)]
                    if not all(np.isfinite(fv)) or not 150<=fv[0]<fv[1]<fv[2]<=5000:fv=[np.nan]*3
                    zp.append([np.log(max(w.sum()*stride/16000,.001)),float(np.dot(rms_db,q)),12*np.log2(phz/med_hz) if np.isfinite(phz) and 60<=phz<=450 and np.isfinite(med_hz) else np.nan,float(np.dot(lp[:,token[j]],q)),float(-np.sum(q*np.log(np.maximum(q,1e-12)))),float(np.log(fv[0])) if np.isfinite(fv[0]) else np.nan,float(np.log(fv[1]/fv[0])) if np.isfinite(fv[0]) else np.nan,float(np.log(fv[2]/fv[1])) if np.isfinite(fv[1]) else np.nan])
                    zv.append(z1);ss.append(st);ident.append(IDX[ref[j]])
                stress=np.asarray(ss);primary=int(np.flatnonzero(stress==1)[0])
                dictfeat=np.r_[len(vowels),primary/(len(vowels)-1),end-begin,begin==0,end==len(ref),np.eye(39)[ident[primary]]]
                context=np.r_[np.log(max(len(x)/16000,.001)),len(ref)/(len(x)/16000),np.log(max(sum(len(spans[j]) for j in range(begin,end))*stride/16000,.001)),finite_stat(rms_db,np.ptp)]
                X.append(np.r_[dictfeat,relative(np.asarray(zv),stress),relative(np.asarray(zp),stress),context]);Y.append(y);S.append(str(row["speaker"]));H.append(digest)
            audit["used_clips"]+=1
            if audit["used_clips"]%150==0:print("STRESS_FULL_PROGRESS",json.dumps(dict(clips=audit["used_clips"],words=len(X))),flush=True)
    X=np.asarray(X);Y=np.asarray(Y);S=np.asarray(S);keep=~np.isin(np.asarray(H),list(dups))
    X,Y,S=X[keep],Y[keep],S[keep]
    print("STRESS_FULL_BANK",json.dumps(dict(audit=audit,words=len(Y),speakers=len(set(S)),duplicates_excluded=len(dups))),flush=True)
    return X,Y,S
def main():
    p=argparse.ArgumentParser();p.add_argument("--parquet",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);X,Y,S=bank(a.parquet)
    # Same fixed speaker hash policy as earlier word-stress experiment.
    order=sorted(set(S),key=lambda s:hashlib.sha256(("word-stress-v1:"+s).encode()).digest())
    n=len(order);parts=[order[:int(.6*n)],order[int(.6*n):int(.8*n)],order[int(.8*n):]]
    f,c,d=[np.flatnonzero(np.isin(S,part)) for part in parts];low=Y<8
    assert all(len(np.unique(low[ix]))==2 for ix in (f,c,d))
    print("STRESS_FULL_SPLIT",json.dumps(dict(words=list(map(len,(f,c,d))),low=[int(low[ix].sum()) for ix in (f,c,d)],speakers=list(map(len,parts)),scope="reused train-speaker development; not syllable correctness")),flush=True)
    def metric(y,p):
        p=np.clip(p,0,10)
        def corr(a,b):return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-9 and np.std(b)>1e-9 else None
        return dict(mae=float(np.mean(abs(y-p))),pearson=corr(y,p),spearman=corr(rankdata(y),rankdata(p)))
    def detect(name,cp,dp):
        def met(p,ix,t):
            pred=p>=t;tp=int((pred&low[ix]).sum());fp=int((pred&~low[ix]).sum());fn=int((~pred&low[ix]).sum())
            return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,true_speakers=len(set(S[ix][pred&low[ix]])))
        best=None
        for t in np.unique(np.r_[np.linspace(0,1,101),np.quantile(cp,np.linspace(.5,1,101))]):
            m=met(cp,c,t);n=m["tp"]+m["fp"]
            if n>=20 and m["precision"]>=.9 and m["true_speakers"]>=3 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
        print("STRESS_FULL_DETECT",json.dumps(dict(arm=name,threshold=best[0] if best else None,calibration=best[1] if best else None,development=met(dp,d,best[0] if best else np.inf),ap=float(average_precision_score(low[d],dp)),release_approved=False)),flush=True)
    print("STRESS_FULL_BASE",json.dumps(dict(median=metric(Y[d],np.full(len(d),np.median(Y[f]))),low_prevalence=float(low[d].mean()))),flush=True)
    # 44 dictionary features, then six hard-window relative statistics, then
    # sixteen posterior relative statistics and four utterance context features.
    for width,name in [(44,"dictionary"),(50,"hard_vowel"),(66,"posterior_vowel"),(70,"posterior_context")]:
        x=X[:,:width]
        for label,model in [("ridge",make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True),StandardScaler(),Ridge(alpha=20))),("median_hgb",HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=120,max_leaf_nodes=7,l2_regularization=5,random_state=762))]:
            model.fit(x[f],Y[f])
            print("STRESS_FULL_REG",json.dumps(dict(arm=name+"_"+label,cal=metric(Y[c],model.predict(x[c])),dev=metric(Y[d],model.predict(x[d])))),flush=True)
        for label,model in [("logistic",make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.1,max_iter=300))),("hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=5,random_state=762))]:
            model.fit(x[f],low[f]);detect(name+"_"+label,model.predict_proba(x[c])[:,1],model.predict_proba(x[d])[:,1])
if __name__=="__main__":main()
