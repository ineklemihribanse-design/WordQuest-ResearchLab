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
results=[]
print("PHONE_INVENTORY",json.dumps(inventory),flush=True)
for a,b in pairs:
    sets={}
    for group in ("fit","cal","dev"):
        rr=[(z,int(s==b)) for g,s,z in rows if g==group and s in (a,b)]
        sets[group]=(np.stack([z for z,y in rr]),np.array([y for z,y in rr])) if rr else (np.empty((0,len(rows[0][2]))),np.empty(0,dtype=int))
    support={k:np.bincount(y,minlength=2).tolist() for k,(x,y) in sets.items()}
    if min(support["fit"])<100 or min(support["cal"])<20 or min(support["dev"])<20:
        results.append(dict(pair=[a,b],support=support,status="insufficient"));continue
    xx,yy=sets["fit"];rng=np.random.default_rng(762)
    balanced=np.concatenate([rng.choice(np.flatnonzero(yy==i),min(max(support["fit"]),12000),replace=support["fit"][i]<min(max(support["fit"]),12000)) for i in (0,1)])
    rng.shuffle(balanced)
    for kind,clf in [("lr_baseline",LogisticRegression(max_iter=350,class_weight="balanced")),("lr_temporal",LogisticRegression(max_iter=350,class_weight="balanced")),("hgb_temporal",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=24,l2_regularization=5,class_weight="balanced",random_state=762)),("mlp_balanced",MLPClassifier(hidden_layer_sizes=(128,64),max_iter=45,random_state=762))]:
        n=76 if kind=="lr_baseline" else xx.shape[1]
        m=make_pipeline(StandardScaler(),clf)
        if kind=="mlp_balanced":m.fit(xx[balanced,:n],yy[balanced])
        else:m.fit(xx[:,:n],yy)
        metrics={}
        for g in ("cal","dev"):
            x,y=sets[g];pred=m.predict(x[:,:n]);metrics[g]=dict(balanced_accuracy=float(balanced_accuracy_score(y,pred)),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())
        results.append(dict(pair=[a,b],model=kind,support=support,metrics=metrics,status="completed"))
        print("PHONE_PAIR",json.dumps(results[-1]),flush=True)
report=dict(source=REPO,revision=info.sha,license=license,counts=counts,rejected=rejected,speakers={k:len(v) for k,v in sp.items()},inventory=inventory,comparisons=results,release_approved=False,scope="weak automatic labels; original train pool reused, expanded speaker-disjoint internal holdouts; e and æ are literal source symbols, no unverified cross-dataset remapping; no true learner error or accent fairness claim; no raw audio, IDs or weights exported")
Path("audit").mkdir(exist_ok=True)
Path("audit/common-phone.json").write_text(json.dumps(report,indent=2))
print("PHONE_TERMINAL",json.dumps(report),flush=True)
assert any(v["status"]=="completed" for v in results)
