"""Public research pilot using public L2-ARCTIC data (CC BY-NC 4.0).
No application source, user audio, per-speaker predictions or trained weights exported.
Zhao et al., https://psi.engr.tamu.edu/l2-arctic-corpus/
Compare identity on expert and automatic windows; exact substitutions separately.
"""
import argparse, collections, concurrent.futures, hashlib, json, re, subprocess, time
import urllib.request, urllib.parse
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import dct
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score

PHONES="AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
IDX={p:i for i,p in enumerate(PHONES)}
GROUPS="ABA SKA YBAA ZHAA;BWC LXC NCC TXHC;ASI RRBI SVBI TNI;HJK HKK YDCK YKWK;EBVS ERMS MBMPS NJS;HQTV PNV THV TLV".split(";")
SPLIT={s:("fit","fit","cal","dev")[i] for g in GROUPS for i,s in enumerate(g.split())}
PIN="81b4ebae862d238ca58e0367d308b9787511e369"
MIRROR="https://github.com/tienanhdev1401/l2arctic_data.git"
INTERVAL=re.compile(r'intervals \[\d+\]:\s*xmin\s*=\s*([0-9.eE+-]+)\s*xmax\s*=\s*([0-9.eE+-]+)\s*text\s*=\s*"([^"]*)"')
VOWELS=set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
def norm(s):return re.sub("[012]$","",s.strip().upper())
def parse(text):
    tier=re.split(r'name\s*=\s*"phones"',text,flags=re.I)
    if len(tier)!=2:return []
    out=[]
    for lo,hi,lab in INTERVAL.findall(tier[1].split("item [",1)[0]):
        v=[x.strip().upper() for x in lab.split(",")]
        p=norm(v[0]);e=IDX.get(p,-1);y=-1;k="unknown"
        if len(v)==3 and p=="SIL" and v[2]=="A":
            k="insertion";y=IDX.get(norm(v[1]),-1)
        elif len(v)==1 and p in ("","SIL","SP","SPN"):continue
        elif len(v)==1 and e>=0:y=e;k="none"
        elif len(v)==3 and v[2]=="S" and e>=0:
            y=IDX.get(norm(v[1]),-1)
            if y>=0 and y!=e:k="substitution"
            else:y=-1
        elif len(v)==3 and v[2]=="D" and v[1]=="SIL":k="deletion"
        out.append((p,e,y,k,float(lo),float(hi)))
    return out
def selftest():
    txt='name = "phones"\n'
    for i,lab in enumerate(["TH,T,s","sil,AH,a","D,sil,d","AX","DH,D*,s","IY1","sil"]):
        txt+=f'intervals [{i+1}]:\n xmin = {i/10}\n xmax = {(i+1)/10}\n text = "{lab}"\n'
    r=parse(txt)
    assert [x[3] for x in r]==["substitution","insertion","deletion","unknown","unknown","none"]
    assert r[0][2]==IDX["T"] and r[3][1]==-1
    assert acoustic(np.zeros(16000),.1,.2).shape==(51,)
    print("label and feature checks passed",flush=True)
def acquire(root,count):
    repo=root/"tree";repo.mkdir()
    subprocess.run(["git","init","-q",str(repo)],check=True)
    subprocess.run(["git","-C",str(repo),"fetch","--depth=1","--filter=blob:none",MIRROR,PIN],check=True,timeout=300)
    assert subprocess.check_output(["git","-C",str(repo),"rev-parse","FETCH_HEAD"],text=True).strip()==PIN
    paths=set(subprocess.check_output(["git","-C",str(repo),"ls-tree","-r","--name-only","FETCH_HEAD"],text=True).splitlines())
    selected=[]
    for sp in sorted(SPLIT):
        candidates=[]
        for q in sorted(paths):
            p=Path(q)
            if p.suffix.lower()!=".textgrid" or p.parent.name!="annotation" or p.parent.parent.name!=sp:continue
            a=str(p.parent.parent/"textgrid"/p.name);w=str(p.parent.parent/"wav"/(p.stem+".wav"))
            if a in paths and w in paths:candidates.append((q,a,w,sp))
        candidates.sort(key=lambda r:hashlib.sha256(("public-boundary-v1:"+r[0]).encode()).digest())
        if len(candidates)<count:raise ValueError("missing public corpus pairs")
        selected+=candidates[:count]
    base="https://raw.githubusercontent.com/tienanhdev1401/l2arctic_data/"+PIN+"/"
    def download(p):
        dst=root/"data"/p;dst.parent.mkdir(parents=True,exist_ok=True)
        for retry in range(3):
            try:
                with urllib.request.urlopen(base+urllib.parse.quote(p),timeout=45) as r:b=r.read(5_000_001)
                if not 0<len(b)<=5_000_000:raise ValueError("file too large")
                dst.write_bytes(b);return
            except Exception:
                if retry==2:raise
                time.sleep(retry+1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(download,[p for q in selected for p in q[:3]]))
    return [(root/"data"/g,root/"data"/a,root/"data"/w,sp) for g,a,w,sp in selected]
def acoustic(x,lo,hi):
    # Five time slices, independent spectral/temporal evidence. Input normalized mono.
    z=[]
    for f in (.12,.31,.5,.69,.88):
        c=int((lo+(hi-lo)*f)*16000);a=x[max(0,c-200):min(len(x),c+200)]
        a=np.pad(a,(0,400-len(a)))
        power=abs(np.fft.rfft(a*np.hanning(400),512))**2
        bands=np.log(1e-9+np.array([p.sum() for p in np.array_split(power[1:],16)]))
        cep=dct(bands,norm="ortho")[1:8]
        ac=np.fft.irfft(power,512);period=np.max(ac[40:200])/max(ac[0],1e-9)
        z.extend([*cep,np.log(np.mean(a*a)+1e-9),period,float(np.mean(np.signbit(a[1:])!=np.signbit(a[:-1])))])
    return np.array(z+[np.log(max(hi-lo,.001))],dtype=np.float32)
def align(lp,ref,blank):
    path=np.full(2*len(ref)+1,blank,dtype=int);path[1::2]=ref
    prev=np.full(len(path),-np.inf);prev[0]=0;back=np.zeros((len(lp),len(path)),np.int8)
    allow=np.r_[[False,False],(path[2:]!=blank)&(path[2:]!=path[:-2])]
    for i,row in enumerate(lp):
        two=np.r_[[-np.inf,-np.inf],prev[:-2]];two[~allow]=-np.inf
        m=np.stack([prev,np.r_[-np.inf,prev[:-1]],two]);back[i]=m.argmax(0);prev=m.max(0)+row[path]
    s=len(path)-1 if prev[-1]>=prev[-2] else len(path)-2
    if not np.isfinite(prev[s]):return None
    states=[]
    for i in range(len(lp)-1,-1,-1):
        states.append(s);s-=int(back[i,s])
    state=np.array(states[::-1]);spans=[np.flatnonzero(state==2*i+1) for i in range(len(ref))]
    return spans if all(len(a) for a in spans) else None
def collect(files,with_model):
    model=None
    if with_model:
        import torch
        from transformers import AutoFeatureExtractor,AutoModelForCTC
        from huggingface_hub import snapshot_download
        torch.set_num_threads(2)
        folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision="132c3327b3150dc081f14035e1d31adb6db5074a",allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
        ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
        model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
        vocab=json.load(open(folder+"/vocab.json"))
        ids={}
        for t,i in vocab.items():
            p=norm(t)
            if p in IDX:
                if p in ids:raise ValueError("ambiguous phone vocabulary")
                ids[p]=i
        assert set(ids)==set(PHONES)
        tid=np.array([ids[p] for p in PHONES]);blank=model.config.pad_token_id
        stride=1;receptive=1
        for k,s in zip(model.config.conv_kernel,model.config.conv_stride):
            receptive+=(k-1)*stride;stride*=s
    rows=[];skips=collections.Counter();boundary=[];ctc=[]
    for i,(g,a,w,sp) in enumerate(files):
        gold=parse(g.read_text(encoding="utf-8-sig"));auto=parse(a.read_text(encoding="utf-8-sig"))
        skips.update("gold_"+r[3] for r in gold);gold=[r for r in gold if r[3]!="insertion"]
        if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:
            skips["sequence_mismatch"]+=1;continue
        sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:skips["audio"]+=1;continue
        x=x.astype(np.float32)/32768
        if sr!=16000:x=resample_poly(x,16000,sr)
        dur=len(x)/16000
        if not .5<=dur<=15:skips["duration"]+=1;continue
        chosen=[]
        for j,(r,t) in enumerate(zip(gold,auto)):
            p,e,y,k,lo,hi=r;al,ah=t[4:]
            if e<0 or y<0 or k not in ("none","substitution"):continue
            if not(0<=lo<hi<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(hi-lo,ah-al)>=.02):skips["bounds"]+=1;continue
            chosen.append((j,e,y,lo,min(hi,dur),al,min(ah,dur)))
        if not chosen:continue
        if with_model:
            with torch.inference_mode():
                o=model(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
            lp=o.logits[0].log_softmax(-1).numpy()
            last=o.hidden_states[-1][0].numpy();mid=o.hidden_states[len(o.hidden_states)//2][0].numpy()
            centers=(np.arange(len(lp))*stride+(receptive-1)/2)/16000
            spans=align(lp,tid[np.array([r[1] for r in gold])],blank) if all(r[1]>=0 for r in gold) else None
            def pool(h,lo,hi):
                ix=np.flatnonzero((centers>=lo)&(centers<hi))
                if not len(ix):ix=np.array([np.argmin(abs(centers-(lo+hi)/2))]);skips["nearest_frame"]+=1
                return h[ix].mean(0)
        for j,e,y,lo,hi,al,ah in chosen:
            gfeat=[acoustic(x,lo,hi)];afeat=[acoustic(x,al,ah)]
            if with_model:
                for features,l,h in [(gfeat,lo,hi),(afeat,al,ah)]:
                    features.extend([np.r_[pool(last,l,h),pool(lp[:,tid],l,h)],pool(mid,l,h)])
                if spans is not None and SPLIT[sp]=="dev":
                    ss=spans[j];cl=max(0,centers[ss[0]]-stride/32000);ch=min(dur,centers[ss[-1]]+stride/32000)
                    ctc.append([abs(cl-lo)*1000,abs(ch-hi)*1000,abs(al-lo)*1000,abs(ah-hi)*1000])
            rows.append((e,y,sp,gfeat,afeat))
            if SPLIT[sp]=="dev":boundary.append([abs(lo-al)*1000,abs(hi-ah)*1000])
        if (i+1)%20==0:print("CLIPS",i+1,"POSITIONS",len(rows),flush=True)
    E=np.array([r[0] for r in rows]);Y=np.array([r[1] for r in rows]);S=np.array([r[2] for r in rows])
    n=len(rows[0][3]);G=[np.stack([r[3][j] for r in rows]) for j in range(n)];A=[np.stack([r[4][j] for r in rows]) for j in range(n)]
    print("CORPUS_AUDIT",json.dumps(dict(positions=len(E),changes=int((E!=Y).sum()),skips=skips,split={k:dict(positions=int(sum(SPLIT[s]==k for s in S)),speakers=len({s for s in S if SPLIT[s]==k})) for k in ("fit","cal","dev")},auto_median_boundary_error_ms=np.median(boundary,axis=0).tolist(),ctc_median_boundary_error_ms=np.median(ctc,axis=0).tolist() if ctc else None)),flush=True)
    return E,Y,S,G,A
def predict(G,A,Y,fit,test):
    n=len(G);out=np.zeros((len(test),n,39),dtype=np.float32)
    for j in range(n):
        sc=StandardScaler().fit(G[j][fit]);z=sc.transform(G[j][fit]).clip(-10,10);t=sc.transform(A[j][test]).clip(-10,10)
        if j==0:
            for k in range(39):
                yy=Y[fit]==k
                if yy.sum()<8 or (~yy).sum()<8:continue
                m=LogisticRegression(C=.3,class_weight="balanced",max_iter=150).fit(z,yy)
                out[:,j,k]=m.predict_proba(t)[:,1]
        elif j==1:
            m=LogisticRegression(C=.2,class_weight="balanced",max_iter=200).fit(z,Y[fit])
            out[:,j,m.classes_]=m.predict_proba(t)
        else:
            rng=np.random.default_rng(762);ix=np.concatenate([rng.choice(np.flatnonzero(Y[fit]==k),min(150,(Y[fit]==k).sum()),replace=False) for k in range(39)])
            m=KNeighborsClassifier(n_neighbors=7,metric="cosine",algorithm="brute",weights="distance",n_jobs=1).fit(z[ix],Y[fit][ix])
            out[:,j,m.classes_]=m.predict_proba(t)
    return out
def evaluate(name,cal_score,cal_pred,dev_score,dev_pred,E,Y,S,c,d):
    def measure(score,pred,idx,t):
        err=E[idx]!=Y[idx];a=np.isfinite(score)&(score>=t)&(pred>=0)&(pred!=E[idx])
        tp=int((a&err&(pred==Y[idx])).sum());fp=int(a.sum())-tp;fn=int(err.sum())-tp
        return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,clean_far=float((a&~err).sum()/max(1,(~err).sum())),alerts=int(a.sum()),speakers=len(set(S[idx][a])))
    best=None
    for t in np.linspace(0,1,101):
        m=measure(cal_score,cal_pred,c,t);n=m["alerts"]
        if n<20 or m["speakers"]<3 or m["precision"]<.95 or m["clean_far"]>=.01:continue
        q=m["precision"];lo=(q+1.96**2/(2*n)-1.96*np.sqrt(q*(1-q)/n+1.96**2/(4*n*n)))/(1+1.96**2/n)
        if lo>=.8 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
    r=measure(dev_score,dev_pred,d,best[0] if best else np.inf)
    rank=np.where(np.isfinite(dev_score)&(dev_pred!=E[d]),dev_score,-1)
    print("DIAGNOSIS",json.dumps(dict(arm=name,threshold=best[0] if best else None,calibration=best[1] if best else None,development=r,candidate_AP=float(average_precision_score(E[d]!=Y[d],rank)),release_approved=False)),flush=True)
def candidates(scores,E,Y):
    x=[];y=[];pos=[];alts=[]
    for i,row in enumerate(scores):
        best=row.argmax(1)
        for p in sorted(set(best)-{E[i]}):
            x.append(np.r_[row[:,p],row[:,E[i]],row[:,p]-row[:,E[i]],best==p,np.eye(39)[E[i]],np.eye(39)[p]])
            y.append(p==Y[i] and E[i]!=Y[i]);pos.append(i);alts.append(p)
    return np.asarray(x),np.asarray(y),pos,alts
def best_candidate(prob,pos,alts,n):
    s=np.full(n,-np.inf);a=np.full(n,-1,dtype=int)
    for p,i,j in zip(prob,pos,alts):
        if p>s[i]:s[i]=p;a[i]=j
    return s,a
def run(E,Y,S,G,A):
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert min(map(len,(f,c,d)))>0 and all((E[i]!=Y[i]).sum()>=5 for i in (f,c,d))
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    print("EXPERT_SUPPORT",json.dumps({p:dict(fit_identity=int((Y[f]==i).sum()),fit_changed_target=int(((E[f]==i)&(E[f]!=Y[f])).sum()),fit_speakers=len(set(S[f][Y[f]==i]))) for i,p in enumerate(PHONES)}),flush=True)
    pred=predict(G,A,Y,f,np.r_[c,d]);oracle=predict(G,G,Y,f,d)
    names=["B_spectral_39_ovr","A_hubert_gold","C_alternative_shared_hubert_retrieval"][:len(G)]
    for j,name in enumerate(names):
        pp=pred[:,j];top=pp.argmax(1)
        print("IDENTITY",json.dumps(dict(arm=name,auto_accuracy=float((top[len(c):]==Y[d]).mean()),expert_accuracy=float((oracle[:,j].argmax(1)==Y[d]).mean()),auto_exact_sub=int(((E[d]!=Y[d])&(top[len(c):]==Y[d])).sum()),errors=int((E[d]!=Y[d]).sum()))),flush=True)
        evaluate(name,pp[:len(c)].max(1),top[:len(c)],pp[len(c):].max(1),top[len(c):],E,Y,S,c,d)
    if len(G)<3:return
    # A and C_alt share encoder; correlations explicitly measured.
    fail=(pred[len(c):].argmax(2)!=Y[d,None]).astype(float)
    print("CORRELATION",json.dumps([float(np.corrcoef(fail[:,i],fail[:,j])[0,1]) if fail[:,i].std() and fail[:,j].std() else None for i,j in ((0,1),(0,2),(1,2))]),flush=True)
    oof=np.zeros((len(f),3,39),dtype=np.float32)
    for train,held in GroupKFold(n_splits=3).split(f,groups=S[f]):
        oof[held]=predict(G,A,Y,f[train],f[held])
    x,y,_,_=candidates(oof,E[f],Y[f]);xc,_,pc,ac=candidates(pred[:len(c)],E[c],Y[c]);xd,_,pd,ad=candidates(pred[len(c):],E[d],Y[d])
    if len(x)<20 or len(set(y))<2 or not len(xc) or not len(xd):print("FUSION_INSUFFICIENT");return
    from sklearn.neural_network import MLPClassifier
    for name,m in [("logistic",LogisticRegression(C=.1,class_weight="balanced",max_iter=200)),("mlp",MLPClassifier(hidden_layer_sizes=(32,),max_iter=35,random_state=762))]:
        m.fit(x,y);cs,cp=best_candidate(m.predict_proba(xc)[:,1],pc,ac,len(c));ds,dp=best_candidate(m.predict_proba(xd)[:,1],pd,ad,len(d))
        evaluate("crossfit_fusion_"+name,cs,cp,ds,dp,E,Y,S,c,d)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path);p.add_argument("--per-speaker",type=int,default=12);p.add_argument("--hubert",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args();selftest()
    if not a.self_test:
        assert a.work and 1<=a.per_speaker<=30
        a.work.mkdir(parents=True,exist_ok=True)
        run(*collect(acquire(a.work,a.per_speaker),a.hubert))
