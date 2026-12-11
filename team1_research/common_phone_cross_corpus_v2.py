"""Bounded CC0 Common Phone pilot; no accent or speaker identity as input.
Automatic MAUS alignment is weak supervision, not a true error label.
Use only adult train rows, anonymous speaker groups, never identify people.
"""
import io,json,hashlib,collections,os
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from huggingface_hub import HfApi,hf_hub_download
import pyarrow.parquet as pq
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,confusion_matrix
from sklearn.neural_network import MLPClassifier
RATE=16000
REPO="pklumpp/CommonPhoneDataset"
api=HfApi(token=False)
info=api.dataset_info(REPO,files_metadata=True)
license=info.card_data.to_dict().get("license")
assert license in ("cc0-1.0",["cc0-1.0"]) and not info.private and not info.gated
files=sorted([s for s in info.siblings if s.rfilename.endswith(".parquet") and "train" in s.rfilename.lower() and s.size and s.size<800_000_000],key=lambda x:x.rfilename)
assert files,"No bounded train parquet; inspect manifest"
assert info.sha=="3635a95a34c4d20337f30499e0d9ba0be30fdae3","source revision changed; review first"
print("PHONE_SOURCE",json.dumps(dict(revision=info.sha,license=license,shards=len(files))),flush=True)
# Do not collapse ambiguous vowels or dialect-dependent variants.
pairs=[("ɪ","iː"),("θ","t"),("æ","ɛ"),("ʊ","uː"),("v","w"),("ð","d"),("s","ʃ"),("z","s")]
pairs += [("æ","e"),("p","b"),("t","d"),("k","ɡ"),("f","v"),("m","n"),("n","ŋ"),("l","ɹ"),("s","θ"),("ʃ","tʃ")]
target=set(sum((list(p) for p in pairs),[]))
inventory=collections.Counter()
adult={"twenties","thirties","fourties","forties","fifties","sixties","seventies","eighties","nineties"}
# anonymous ID only for partition assignment, never stored in reports.
def partition(s):
    n=int(hashlib.sha256(("common-phone-v1:"+s).encode()).hexdigest()[:8],16)%10
    return "fit" if n<7 else "cal" if n<9 else "dev"
from scipy.fft import dct
from sklearn.ensemble import HistGradientBoostingClassifier
FFT_HZ=np.fft.rfftfreq(1024,1/RATE)
BANDS=[(FFT_HZ>=lo)&(FFT_HZ<hi) for lo,hi in zip(np.geomspace(80,7900,25)[:-1],np.geomspace(80,7900,25)[1:])]
assert all(b.any() for b in BANDS), "empty FFT band"
HZ=np.fft.rfftfreq(512,1/RATE)
MEL=lambda z:2595*np.log10(1+z/700)
EDGE=700*(10**(np.linspace(MEL(70),MEL(7900),34)/2595)-1)
BANK=np.maximum(0,np.minimum((HZ[None,:]-EDGE[:-2,None])/(EDGE[1:-1,None]-EDGE[:-2,None]),(EDGE[2:,None]-HZ[None,:])/(EDGE[2:,None]-EDGE[1:-1,None])))
assert BANK.shape==(32,257) and (BANK.sum(1)>0).all()
def feature(x):
    x=np.asarray(x,dtype=np.float32)
    if len(x)<320:return None
    x=x-x.mean()
    power=float(np.mean(x*x))
    if power<1e-8:return None
    x=x/np.sqrt(power+1e-8)
    # Preserve temporal evolution using five equally spaced windows, mel
    # energy, cepstral shape, spectral dynamics and voicing autocorrelation.
    ff=[]
    for part in np.array_split(x,3):
        spec=abs(np.fft.rfft(part*np.hanning(len(part)),n=1024))**2
        ff.extend(np.log1p(np.mean(spec[b])) for b in BANDS)
        ff.append(float(np.mean(part[:-1]*part[1:]<0)))
    ff.append(np.log(len(x)/RATE))
    pad=np.pad(x,(200,200),mode="reflect")
    frames=[]
    for center in np.linspace(0,len(x)-1,5).astype(int):
        u=pad[center:center+400]
        p=abs(np.fft.rfft(u*np.hanning(400),n=512))**2
        logmel=np.log(BANK@p+1e-6)
        cep=dct(logmel,type=2,norm="ortho")[:16]
        ac=np.correlate(u,u,mode="full")[399:]/(np.dot(u,u)+1e-6)
        voicing=ac[40:201]
        frames.append(np.r_[logmel,cep,voicing.max(),(voicing.argmax()+40)/RATE,np.mean(u[:-1]*u[1:]<0)])
    z=np.stack(frames)
    ff.extend(z.ravel());ff.extend(np.diff(z,axis=0).mean(0));ff.extend(z.std(0))
    return np.asarray(ff,dtype="f")
for freq in (150,440,1400,4000):
    tone=np.sin(2*np.pi*freq*np.arange(RATE//10)/RATE)
    probe=feature(tone)
    assert probe.shape==(433,) and np.isfinite(probe).all()
    assert abs(probe[75]-np.log(.1))<1e-6
print("PHONE_FEATURE_SELFTEST_OK",flush=True)
rows=[];sp=collections.defaultdict(set);counts=collections.Counter();seen=set();rejected=collections.Counter()
# Bounded pilot: maximum 19 eligible shards, 15000 adult English utterances.
for shard in files:
    if counts["utterances"]>=15000:break
    p=hf_hub_download(REPO,shard.rfilename,repo_type="dataset",revision=info.sha,token=False)
    if shard.lfs and shard.lfs.sha256:
        with open(p,"rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==shard.lfs.sha256
    pf=pq.ParquetFile(p)
    for batch in pf.iter_batches(batch_size=32,columns=["speaker","audio","language","age","labels"]):
        for row in batch.to_pylist():
            if counts["utterances"]>=15000:break
            if row["language"] not in ("en","english"):continue
            if str(row["age"]).lower() not in adult:continue
            speaker=row["speaker"]
            if not speaker:continue
            b=row["audio"]["bytes"]
            if not b:rejected["no_bytes"]+=1;continue
            digest=hashlib.sha256(b).digest()
            if digest in seen:continue
            seen.add(digest)
            try:
                x,sr=sf.read(io.BytesIO(b),dtype="float32",always_2d=True)
            except Exception:rejected["decode"]+=1;continue
            if sr<8000 or len(x)/sr>50:rejected["audio"]+=1;continue
            x=x.mean(1)
            if sr!=RATE:
                g=gcd(sr,RATE);x=resample_poly(x,RATE//g,sr//g)
            group=partition(speaker);sp[group].add(speaker);counts["utterances"]+=1
            for v in row["labels"]:
                symbol=v["symbol"];inventory[symbol]+=1
                if symbol not in target:continue
                start,end=float(v["start"]),float(v["end"])
                if not 0<=start<end<=len(x)/RATE+.02 or end-start>.5:continue
                feat=feature(x[int(start*RATE):min(len(x),int(end*RATE))])
                if feat is None:rejected["short_or_silent"]+=1;continue
                if not np.isfinite(feat).all():raise ValueError("nonfinite acoustic features")
                rows.append((group,symbol,feat));counts["segments"]+=1
    print("PHONE_PROGRESS",json.dumps(dict(counts=counts,speakers={k:len(v) for k,v in sp.items()})),flush=True)
assert counts["segments"]>1000 and len(rows)>1000 and all(len(sp[k])>=20 for k in ("fit","cal","dev"))
assert not(sp["fit"]&sp["cal"] or sp["fit"]&sp["dev"] or sp["cal"]&sp["dev"])

# Fit only external Common Phone speakers. Cal/dev from a different learner
# corpus; no learner audio used to fit the acoustic pair classifiers.
models={}
def canon(p):return p.replace("ː","").replace("ɡ","g").replace("ɹ","r")
for a,b in pairs:
    if a=="e" or b=="e":continue  # do not assume source /e/ == /ɛ/
    rr=[(z,int(p==b)) for g,p,z in rows if g=="fit" and p in (a,b)]
    if not rr:continue
    y=np.array([v for z,v in rr])
    if min(np.bincount(y,minlength=2))<100:continue
    x=np.stack([z for z,v in rr])
    m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=350,class_weight="balanced")).fit(x,y)
    models[(canon(a),canon(b))]=m
assert len(models)>=6
del rows
print("BRIDGE_TRAINED",json.dumps({"pairs":len(models),"fit_speakers":len(sp["fit"])}),flush=True)
import re,math,sys
from collections import Counter,defaultdict
from scipy.special import logsumexp
import onnxruntime as ort
sys.path.insert(0,"research/speechdata")
from reference_phones import IPA
def pinned(repo,revision,name,known_sha=None):
    info=api.model_info(repo,revision=revision,files_metadata=True)
    assert info.sha==revision
    m=next(x for x in info.siblings if x.rfilename==name)
    p=Path(hf_hub_download(repo,name,revision=revision))
    with p.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    if known_sha:assert sha==known_sha
    if m.lfs:assert sha==m.lfs.sha256
    assert m.size==p.stat().st_size
    return p,sha
qrepo="kita0811/eigo-phoneme-lite";qrev="64127cf26a0e7a731bd2db09e01eb2dded33a7ab"
qpath,qsha=pinned(qrepo,qrev,"onnx/model_q4.onnx","f151e16df4b8fa10650c03eb8908a3a0dddc8936171be23adce72f5ef059fb0e")
vpath,_=pinned("vitouphy/wav2vec2-xls-r-300m-timit-phoneme","bef918530717a49a4c5cf20bc4e364e885cb6a5b","vocab.json")
qv=json.loads(vpath.read_text())
assert len(qv)==42 and set(qv.values())==set(range(42)) and qv["[PAD]"]==41
def normalize(t):
    return t.replace("ː","").replace("ɡ","g").replace("ɹ","r").replace("ʧ","tʃ").replace("ʤ","dʒ")
allowed={normalize(p) for p in ["ɑ","æ","ʌ","ɔ","aʊ","aɪ","b","tʃ","d","ð","ɛ","ɝ","eɪ","f","ɡ","h","ɪ","i","dʒ","k","l","m","n","ŋ","oʊ","ɔɪ","p","ɹ","s","ʃ","t","θ","ʊ","u","v","w","j","z","ʒ","ə","ɚ"]}
qlabels=[None]*44
qsep={v for k,v in qv.items() if k in (" ","|") and v!=41}
for k,v in qv.items():
    if normalize(k) in allowed:qlabels[v]=normalize(k)
def neutral(p):return "ʌ" if p=="ə" else "ɝ" if p=="ɚ" else p
def project(raw,labels,blank,sep):
    groups=defaultdict(list)
    for i,p in enumerate(labels):
        if p is not None and i!=blank and i not in sep:groups[neutral(p)].append(i)
    order=sorted(groups);ids={p:i+1 for i,p in enumerate(order)}
    lp=raw-logsumexp(raw,axis=1,keepdims=True)
    return np.column_stack([logsumexp(lp[:,[blank,*sorted(sep)]],axis=1)]+[logsumexp(lp[:,groups[p]],axis=1) for p in order]),ids
def posterior(lp,seq):
    if not seq:return None,None
    states=np.zeros(2*len(seq)+1,dtype=int);states[1::2]=seq
    skip=np.zeros(len(states),dtype=bool);skip[2:]=(states[2:]!=0)&(states[2:]!=states[:-2])
    emit=lp[:,states]
    forward=np.full_like(emit,-np.inf);prev=np.full(len(states),-np.inf);prev[0]=0.
    for t in range(len(lp)):
        prev=emit[t]+np.logaddexp(np.logaddexp(prev,np.r_[-np.inf,prev[:-1]]),np.where(skip,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf))
        forward[t]=prev
    z=float(np.logaddexp(prev[-1],prev[-2]))
    if not np.isfinite(z):return None,None
    backward=np.full_like(emit,-np.inf);backward[-1,-2:]=0.
    for t in range(len(lp)-2,-1,-1):
        nxt=backward[t+1]+emit[t+1]
        backward[t]=np.logaddexp(np.logaddexp(nxt,np.r_[nxt[1:],-np.inf]),np.r_[np.where(skip[2:],nxt[2:],-np.inf),-np.inf,-np.inf])
    return z,np.exp(np.minimum(0.,forward+backward-z))
def phone(p):
    if not isinstance(p,str):return None
    k=re.sub(r"[012]$","",p.strip().upper())
    return neutral(normalize(IPA[k])) if k in IPA else None
def labels(row):
    ref=[];scores=[];actual=[];bad=Counter()
    for w in row["words"]:
        ps=[phone(p) for p in w["phones"]]
        qs=w["phones-accuracy"]
        if not ps or None in ps or len(ps)!=len(qs):return None
        if any(not isinstance(q,(int,float)) or not math.isfinite(q) or not 0<=q<=2 for q in qs):return None
        alts={}
        for m in w.get("mispronunciations") or []:
            i=m.get("index");p=phone(m.get("pronounced-phone"))
            if not isinstance(i,int) or not 0<=i<len(ps) or phone(m.get("canonical-phone"))!=ps[i] or qs[i]>=.5:
                bad["invalid_alt"]+=1;continue
            if i in alts:alts[i]=None
            elif p is not None and p!=ps[i]:alts[i]=p
            else:alts[i]=None;bad["unknown_alt"]+=1
        ref.extend(ps);scores.extend(qs);actual.extend([alts.get(i) for i in range(len(ps))])
    return ref,scores,actual,bad

# The Q4 aligner is a research-only baseline; source license must be
# reviewed separately before any shipping use.
opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
sess=ort.InferenceSession(str(qpath),sess_options=opts,providers=["CPUExecutionProvider"])
repo="mispeech/speechocean762"
rev="06385584fad212b26134c656fdd3ccf9f093f33e"
info2=api.dataset_info(repo,revision=rev);assert info2.sha==rev and not info2.gated
shards={k:[f for f in api.list_repo_files(repo,repo_type="dataset",revision=rev) if re.fullmatch("data/"+k+"-.*[.]parquet",f)] for k in ("train","test")}
assert all(shards.values())
files2={k:[pq.ParquetFile(hf_hub_download(repo,f,repo_type="dataset",revision=rev,token=False)) for f in fs] for k,fs in shards.items()}
spk={k:{str(r["speaker"]) for pf in pfs for b in pf.iter_batches(columns=["speaker"],batch_size=512) for r in b.to_pylist()} for k,pfs in files2.items()}
assert not spk["train"]&spk["test"]
cal=set(sorted(spk["train"],key=lambda p:hashlib.sha256(("so762-cal:"+p).encode()).hexdigest())[:max(1,len(spk["train"])//4)])
# Preselect per-speaker rows by order, not by errors; cap CPU usage.
scores={"cal":[], "dev":[]};used=defaultdict(Counter)
stats=defaultdict(Counter)
for split,pfs in files2.items():
    group="cal" if split=="train" else "dev"
    for pf in pfs:
        for batch in pf.iter_batches(columns=["speaker","words","audio"],batch_size=8):
            for row in batch.to_pylist():
                speaker=str(row["speaker"])
                if split=="train" and speaker not in cal:continue
                if used[group][speaker]>=20:continue
                used[group][speaker]+=1
                result=labels(row)
                if result is None:continue
                ref,qs,alts,bad=result
                try:x,sr=sf.read(io.BytesIO(row["audio"]["bytes"]),dtype="float32")
                except Exception:continue
                if sr!=16000 or x.ndim!=1 or not 4000<=len(x)<=160000 or not np.isfinite(x).all():continue
                xx=((x-x.mean())/max(float(x.std()),1e-5))[None,:].astype("f")
                frame=None;probs=None;ids={}
                try:
                    feed={}
                    for v in sess.get_inputs():
                        if v.name=="input_values" and v.type=="tensor(float)":feed[v.name]=xx
                        elif v.name=="attention_mask" and v.type in ("tensor(int32)","tensor(int64)"):feed[v.name]=np.ones(xx.shape,dtype=np.int32 if v.type=="tensor(int32)" else np.int64)
                        else:raise ValueError("unsupported input")
                    raw=[z for z in sess.run(None,feed) if z.ndim==3 and z.shape[0]==1 and z.shape[2]==len(qlabels)]
                    assert len(raw)==1
                    lp,ids=project(raw[0][0],qlabels,41,qsep)
                    if all(p in ids for p in ref):
                        _,frame=posterior(lp,[ids[p] for p in ref]);probs=np.exp(lp)
                except (ValueError,RuntimeError,AssertionError,IndexError):stats[group]["align_failure"]+=1
                for i,(e,q,h) in enumerate(zip(ref,qs,alts)):
                    if .5<=q<1:continue
                    e=canon(e);h=canon(h) if h else None
                    opts=[(a,b,m) for (a,b),m in models.items() if e in (a,b)]
                    if not opts:continue
                    choices={b if e==a else a for a,b,m in opts}
                    # No diagnosis credit for unannotated severe substitutions.
                    # They remain in separate coverage counts, not clean controls.
                    clean=q>=1
                    known=(not clean and h in choices)
                    if not clean and not known:stats[group]["out_of_scope_or_unannotated"]+=1;continue
                    stats[group]["known_errors" if known else "clean_slots"]+=1
                    obs=[]
                    if frame is not None:
                        w=frame[:,2*i+1];total=w.sum()
                        if np.isfinite(w).all() and total>.1:
                            w=w/total;cdf=np.cumsum(w)
                            lo=int(np.searchsorted(cdf,.10));hi=min(len(w)-1,int(np.searchsorted(cdf,.90)))
                            st=int(lo*len(x)/len(w));en=int((hi+1)*len(x)/len(w))
                            z=feature(x[st:en]) if en-st>=320 else None
                            if z is not None and np.isfinite(z).all():
                                mean=w@probs
                                for a,b,m in opts:
                                    alt=b if e==a else a
                                    if alt not in ids or e not in ids:continue
                                    p=float(m.predict_proba(z[None,:])[0,int(e==a)])
                                    base=float(mean[ids[alt]])
                                    obs.append((alt,base,p))
                    stats[group]["covered_known" if known else "covered_clean"]+=int(bool(obs))
                    stats[group]["candidate_known"]+=int(known and any(v[0]==h for v in obs))
                    scores[group].append((clean,known,h,obs))
                stats[group]["utterances"]+=1
                if stats[group]["utterances"]%50==0:print("BRIDGE_PROGRESS",group,dict(stats[group]),flush=True)
assert all(scores.values())
# Exact sorted score sweeps on calibration only. Retain zero-result and
# candidate ceilings even when no policy qualifies.
def vectors(group,mode):
    clean=[];known=[];exact=[];score=[]
    for c,k,h,obs in scores[group]:
        clean.append(c);known.append(k)
        def sc(v):
            alt,b,p=v
            return b if mode=="ctc" else p if mode=="specialist" else np.sqrt(b*p) if mode=="geometric" else b*p
        if not obs:score.append(-np.inf);exact.append(False);continue
        best=max(obs,key=sc);score.append(sc(best));exact.append(k and best[0]==h)
    return tuple(np.asarray(v) for v in (score,exact,known,clean))
def metric(v,t):
    q,e,k,c=v;a=np.isfinite(q)&(q>=t);tp=int((a&e).sum());n=int(a.sum())
    return dict(alerts=n,true=tp,errors=int(k.sum()),clean=int(c.sum()),covered=int(np.isfinite(q).sum()),precision=tp/n if n else None,recall=tp/max(1,int(k.sum())),clean_far=float((a&c).sum()/max(1,int(c.sum()))))
out=[]
for mode in ("ctc","specialist","geometric","product"):
    cal,dev=vectors("cal",mode),vectors("dev",mode)
    q,e,k,c=cal;ix=np.flatnonzero(np.isfinite(q));ix=ix[np.argsort(-q[ix],kind="stable")]
    if len(ix):
        end=np.r_[np.flatnonzero(np.diff(q[ix])!=0),len(ix)-1];tp=np.cumsum(e[ix])[end];far=np.cumsum(c[ix])[end]/max(1,c.sum());prec=tp/(end+1)
    else:end=np.array([],int);tp=far=prec=np.array([])
    for bound in (.002,.01,.05):
        candidates=np.flatnonzero((far<=bound)&(tp>0))
        strict=np.flatnonzero((far<=bound)&(prec>=.95)&(tp>=20)&(tp/max(1,k.sum())>=.70))
        def select(v):
            if not len(v):return None
            j=max(v,key=lambda j:(tp[j],prec[j]));t=float(q[ix[end[j]]]);return dict(threshold=t,cal=metric(cal,t),dev=metric(dev,t))
        item=dict(mode=mode,far=bound,frontier=select(candidates),strict=select(strict),all_covered_cal=metric(cal,-np.inf),all_covered_dev=metric(dev,-np.inf))
        out.append(item);print("CROSS_CORPUS_RESULT",json.dumps(item),flush=True)
report=dict(pair_models=len(models),source_revision=rev,speaker_counts={k:len(v) for k,v in used.items()},stats=stats,comparisons=out,release_approved=False,scope="Common Phone fit only; SpeechOcean natural human substitution labels, full up to 20 per speaker; reused official test development, no independent final acceptance; no deletion/insertion labels; no raw or weights exported")
Path("audit").mkdir(exist_ok=True)
Path("audit/bridge.json").write_text(json.dumps(report,indent=2))
print("CROSS_CORPUS_TERMINAL",json.dumps(report),flush=True)
