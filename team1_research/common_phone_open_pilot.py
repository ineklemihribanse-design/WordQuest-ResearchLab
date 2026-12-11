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
REPO="pklumpp/CommonPhoneDataset"
api=HfApi(token=False)
info=api.dataset_info(REPO,files_metadata=True)
license=info.card_data.to_dict().get("license")
assert license in ("cc0-1.0",["cc0-1.0"]) and not info.private and not info.gated
files=sorted([s for s in info.siblings if s.rfilename.endswith(".parquet") and "train" in s.rfilename.lower() and s.size and s.size<800_000_000],key=lambda x:x.rfilename)
assert files,"No bounded train parquet; inspect manifest"
print("PHONE_SOURCE",json.dumps(dict(revision=info.sha,license=license,shards=len(files))),flush=True)
# Do not collapse ambiguous vowels or dialect-dependent variants.
pairs=[("ɪ","iː"),("θ","t"),("æ","ɛ"),("ʊ","uː"),("v","w"),("ð","d"),("s","ʃ"),("z","s")]
target=set(sum((list(p) for p in pairs),[]))
adult={"twenties","thirties","fourties","forties","fifties","sixties","seventies","eighties","nineties"}
# anonymous ID only for partition assignment, never stored in reports.
def partition(s):
    n=int(hashlib.sha256(("common-phone-v1:"+s).encode()).hexdigest()[:8],16)%10
    return "fit" if n<7 else "cal" if n<9 else "dev"
def feature(x):
    x=np.asarray(x,dtype=np.float32)
    if len(x)<320:return None
    x=x-x.mean()
    power=float(np.mean(x*x))
    if power<1e-8:return None
    x=x/np.sqrt(power+1e-8)
    # Fixed frequency band summaries + zero crossings and duration.
    ff=[]
    for part in np.array_split(x,3):
        spec=abs(np.fft.rfft(part*np.hanning(len(part)),n=1024))**2
        f=np.fft.rfftfreq(1024,1/16000)
        edges=np.geomspace(80,7900,25)
        b=[np.log1p(np.mean(spec[(f>=lo)&(f<hi)])) for lo,hi in zip(edges[:-1],edges[1:])]
        ff.extend(b)
        ff.append(float(np.mean(part[:-1]*part[1:]<0)))
    ff.append(np.log(len(x)/16000))
    return np.asarray(ff,dtype="f")
rows=[];sp=collections.defaultdict(set);counts=collections.Counter();seen=set();rejected=collections.Counter()
# Bounded pilot: maximum six shards, 6000 adult English utterances.
for shard in files[:6]:
    if counts["utterances"]>=6000:break
    p=hf_hub_download(REPO,shard.rfilename,repo_type="dataset",revision=info.sha,token=False)
    if shard.lfs and shard.lfs.sha256:
        with open(p,"rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==shard.lfs.sha256
    pf=pq.ParquetFile(p)
    for batch in pf.iter_batches(batch_size=32,columns=["speaker","audio","language","age","labels"]):
        for row in batch.to_pylist():
            if counts["utterances"]>=6000:break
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
            if sr!=16000:
                g=gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
            group=partition(speaker);sp[group].add(speaker);counts["utterances"]+=1
            for v in row["labels"]:
                symbol=v["symbol"]
                if symbol not in target:continue
                start,end=float(v["start"]),float(v["end"])
                if not 0<=start<end<=len(x)/16000+.02 or end-start>.5:continue
                feat=feature(x[int(start*16000):min(len(x),int(end*16000))])
                if feat is None or not np.isfinite(feat).all():continue
                rows.append((group,symbol,feat));counts["segments"]+=1
    print("PHONE_PROGRESS",json.dumps(dict(counts=counts,speakers={k:len(v) for k,v in sp.items()})),flush=True)
assert len(rows)>1000 and all(len(sp[k])>=20 for k in ("fit","cal","dev"))
assert not(sp["fit"]&sp["cal"] or sp["fit"]&sp["dev"] or sp["cal"]&sp["dev"])
results=[]
for a,b in pairs:
    sets={}
    for group in ("fit","cal","dev"):
        rr=[(z,int(s==b)) for g,s,z in rows if g==group and s in (a,b)]
        sets[group]=(np.stack([z for z,y in rr]),np.array([y for z,y in rr])) if rr else (np.empty((0,76)),np.empty(0,dtype=int))
    support={k:np.bincount(y,minlength=2).tolist() for k,(x,y) in sets.items()}
    if min(support["fit"])<100 or min(support["cal"])<20 or min(support["dev"])<20:
        results.append(dict(pair=[a,b],support=support,status="insufficient"));continue
    for kind,clf in [("lr",LogisticRegression(max_iter=350,class_weight="balanced")),("mlp",MLPClassifier(hidden_layer_sizes=(64,32),max_iter=35,random_state=762))]:
        m=make_pipeline(StandardScaler(),clf).fit(*sets["fit"])
        metrics={}
        for g in ("cal","dev"):
            x,y=sets[g];pred=m.predict(x);metrics[g]=dict(balanced_accuracy=float(balanced_accuracy_score(y,pred)),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())
        results.append(dict(pair=[a,b],model=kind,support=support,metrics=metrics,status="completed"))
report=dict(source=REPO,revision=info.sha,license=license,counts=counts,rejected=rejected,speakers={k:len(v) for k,v in sp.items()},comparisons=results,release_approved=False,scope="adult English official train subset; anonymous speaker-disjoint internal holdouts; automatic phonetic labels; no exact learner error or accent fairness claim; no raw audio, IDs or weights exported")
Path("audit").mkdir(exist_ok=True)
Path("audit/common-phone.json").write_text(json.dumps(report,indent=2))
print("PHONE_TERMINAL",json.dumps(report),flush=True)
assert any(v["status"]=="completed" for v in results)
