"""MSWC official microset: speaker-held-out three/tree word classification.
Labels are lexical, not verified phone errors. Never use word classifier as diagnosis.
"""
import csv,io,os,tarfile,hashlib,pathlib,json,collections
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.fft import dct
from math import gcd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix,balanced_accuracy_score
from huggingface_hub import HfApi
api=HfApi(token=False)
info=api.dataset_info("MLCommons/ml_spoken_words")
lic=info.card_data.to_dict().get("license")
assert lic in ("cc-by-4.0",["cc-by-4.0"]) and not info.gated and not info.private
archive=pathlib.Path(os.environ["ARCHIVE"])
with archive.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()=="4b091336f1a22147653c43259ce534ab53c2a21f57a83c9f7a02866e16b40f2e"
words={"three":0,"tree":1}
def key(p):
    q=pathlib.PurePosixPath(p)
    return q.parent.name.casefold(),q.stem
meta={};conflicts=set()
with tarfile.open(archive,"r:gz") as t:
    members=t.getmembers()
    for m in members:
        if not m.isfile() or not m.name.endswith("en_splits.csv"):continue
        f=t.extractfile(m)
        for row in csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig")):
            row={k.strip().upper():v.strip() for k,v in row.items()}
            if row["WORD"].casefold() not in words:continue
            if row["VALID"].lower() not in ("true","1","yes"):continue
            if not row["SPEAKER"]:continue
            word=row["WORD"].casefold();k=(word,pathlib.PurePosixPath(row["LINK"]).stem)
            value=(row["SPEAKER"],words[word])
            if k in meta and meta[k]!=value:conflicts.add(k)
            meta[k]=value
    for k in conflicts:meta.pop(k,None)
    assert len(meta)>500,"official metadata missing or insufficient"
    print("MSWC_META",json.dumps(dict(valid=len(meta),conflicts=len(conflicts))),flush=True)
    # All recordings from same anonymous speaker remain in one partition.
    def part(s):
        h=int(hashlib.sha256(("mswc-v1:"+s).encode()).hexdigest()[:8],16)%10
        return "fit" if h<7 else "cal" if h<9 else "dev"
    hz=np.fft.rfftfreq(512,1/16000)
    edges=700*(10**(np.linspace(2595*np.log10(1+70/700),2595*np.log10(1+7900/700),34)/2595)-1)
    bank=np.maximum(0,np.minimum((hz[None,:]-edges[:-2,None])/(edges[1:-1,None]-edges[:-2,None]),(edges[2:,None]-hz[None,:])/(edges[2:,None]-edges[1:-1,None])))
    assert (bank.sum(1)>0).all()
    def feat(x):
        x=x-x.mean()
        if x.std()<1e-5:return None
        x=x/x.std()
        # compare initial region vs whole clip, never assume onset is a phone boundary
        pad=np.pad(x,(200,200))
        out=[]
        for ratio in (.4,1.):
            z=[]
            for c in np.linspace(0,int((len(x)-1)*ratio),12).astype(int):
                u=pad[c:c+400]
                p=abs(np.fft.rfft(u*np.hanning(400),n=512))**2
                l=np.log(bank@p+1e-7);z.append(np.r_[l,dct(l,norm="ortho")[:12],np.mean(u[1:]*u[:-1]<0)])
            out.extend(np.stack(z).ravel())
        return np.array(out,dtype="f")
    rows=collections.defaultdict(list);speakers=collections.defaultdict(set);seen=set()
    for m in members:
        if not m.isfile() or not m.name.endswith(".opus"):continue
        p=pathlib.PurePosixPath(m.name)
        if "en" not in p.parts or p.is_absolute() or ".." in p.parts:continue
        k=key(m.name)
        if k not in meta:continue
        sp,y=meta[k];g=part(sp);f=t.extractfile(m);b=f.read()
        digest=hashlib.sha256(b).digest()
        if digest in seen:continue
        seen.add(digest)
        try:x,sr=sf.read(io.BytesIO(b),dtype="float32",always_2d=True)
        except Exception:continue
        if not .08<=len(x)/sr<=3:continue
        x=x.mean(1)
        if sr!=16000:
            d=gcd(sr,16000);x=resample_poly(x,16000//d,sr//d)
        z=feat(x)
        if z is None:continue
        assert np.isfinite(z).all()
        rows[g].append((z,y));speakers[g].add(sp)
assert all(len(speakers[k])>=20 for k in ("fit","cal","dev"))
assert not(speakers["fit"]&speakers["cal"] or speakers["fit"]&speakers["dev"] or speakers["cal"]&speakers["dev"])
data={k:(np.stack([z for z,y in v]),np.array([y for z,y in v])) for k,v in rows.items()}
support={k:np.bincount(y,minlength=2).tolist() for k,(x,y) in data.items()}
assert all(min(v)>=20 for v in support.values())
res=[]
for scope,n in (("initial_region",540),("whole_and_initial",1080)):
    for name,clf in (("lr",LogisticRegression(max_iter=350,class_weight="balanced")),("hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=24,class_weight="balanced",random_state=762))):
        x,y=data["fit"];m=make_pipeline(StandardScaler(),clf).fit(x[:,:n],y)
        metrics={}
        for g in ("cal","dev"):
            x,y=data[g];pred=m.predict(x[:,:n])
            metrics[g]=dict(balanced_accuracy=float(balanced_accuracy_score(y,pred)),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())
        res.append(dict(scope=scope,model=name,metrics=metrics))
report=dict(source="MSWC microset",license=lic,metadata_revision=info.sha,support=support,speakers={k:len(v) for k,v in speakers.items()},results=res,release_approved=False,scope="word identity only; no age filtering possible from microset metadata; same upstream Common Voice as Common Phone so not independent cross-corpus learner validation; no speaker identifiers, raw clips, or weights exported")
pathlib.Path("audit").mkdir(exist_ok=True)
pathlib.Path("audit/mswc-training.json").write_text(json.dumps(report,indent=2))
print("MSWC_TRAINING_TERMINAL",json.dumps(report),flush=True)
