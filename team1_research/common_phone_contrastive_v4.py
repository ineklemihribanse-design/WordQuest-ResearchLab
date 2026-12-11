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
target=set("w ɒ t s ð ə m æ ɪ θ j ʊ uː f k ɔː r z h ɪə l eɪ v e n əʊ p dʒ aɪ d ʃ b ɡ ʌ ŋ iː eə ɔɪ ɑː tʃ ɜː aʊ ʒ ʊə".split())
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
                rows.append((group,symbol,feat,hashlib.sha256(("speaker-local:"+speaker).encode()).digest()[:12]));counts["segments"]+=1
    print("PHONE_PROGRESS",json.dumps(dict(counts=counts,speakers={k:len(v) for k,v in sp.items()})),flush=True)
assert counts["segments"]>1000 and len(rows)>1000 and all(len(sp[k])>=20 for k in ("fit","cal","dev"))
assert not(sp["fit"]&sp["cal"] or sp["fit"]&sp["dev"] or sp["cal"]&sp["dev"])

# Actual supervised contrastive learning across speakers on the public
# source inventory, which is not a claimed 1:1 ARPABET mapping.
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
labels=sorted({p for g,p,z,sp in rows if g=="fit"})
labels=[p for p in labels if sum(1 for g,q,z,sp in rows if g=="fit" and q==p)>=80]
index={p:i for i,p in enumerate(labels)}
data={}
for g in ("fit","cal","dev"):
    rr=[(z,index[p],s) for k,p,z,s in rows if k==g and p in index]
    data[g]=(np.stack([z for z,y,s in rr]),np.array([y for z,y,s in rr]),np.array([s for z,y,s in rr],dtype="S12"))
assert len(labels)>=30
X,Y,S=data["fit"];sc=StandardScaler().fit(X);del rows
Z={k:torch.from_numpy(sc.transform(v[0]).clip(-12,12).astype("f")) for k,v in data.items()}
yy={k:torch.from_numpy(v[1]) for k,v in data.items()}
# Precompute class pools; sample across different fit speakers per class.
pool=[np.flatnonzero(Y==i) for i in range(len(labels))]
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.body=nn.Sequential(nn.Linear(X.shape[1],256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,128))
        self.head=nn.Linear(128,len(labels))
    def forward(self,x):
        z=self.body(x);return self.head(z),F.normalize(z,dim=1)
def metric(net,k):
    net.eval();pred=[]
    with torch.no_grad():
        for x in Z[k].split(1024):pred.append(net(x)[0].argmax(1).numpy())
    p=np.concatenate(pred);y=data[k][1]
    support=np.bincount(y,minlength=len(labels));correct=np.bincount(y[p==y],minlength=len(labels))
    valid=support>=10
    return dict(accuracy=float((p==y).mean()),macro_recall=float((correct[valid]/support[valid]).mean()),classes=int(valid.sum()),per_class={q:dict(n=int(support[i]),recall=float(correct[i]/support[i]) if support[i] else None) for i,q in enumerate(labels)})
out=[]
for arm in ("ce","supcon","supcon_hard_margin"):
    torch.manual_seed(762);rng=np.random.default_rng(762);net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02);best=None;state=None
    for ep in range(10):
        net.train();losses=[];anchors=0
        for step in range(220):
            ix=[]
            for candidates in pool:
                selected=[];used=set()
                for i in rng.choice(candidates,min(len(candidates),48),replace=False):
                    if S[i] in used:continue
                    selected.append(int(i));used.add(S[i])
                    if len(selected)==6:break
                ix.extend(selected)
            ix=np.array(ix);rng.shuffle(ix);x=Z["fit"][ix];y=yy["fit"][ix]
            p,z=net(x);L=F.cross_entropy(p,y)
            if arm!="ce":
                sim=z@z.T/.10
                eye=torch.eye(len(y),dtype=torch.bool);same=y[:,None]==y[None,:]
                cross=torch.from_numpy(S[ix,None]!=S[ix][None,:]);positive=same&cross&~eye
                logits=sim.masked_fill(eye,-1e4);lp=logits-logits.logsumexp(1,keepdim=True)
                valid=positive.any(1);anchors+=int(valid.sum())
                if valid.any():L=L+.25*(-(lp*positive).sum(1)/positive.sum(1).clamp_min(1))[valid].mean()
                if arm=="supcon_hard_margin":
                    can=p.gather(1,y[:,None]).flatten();rival=p.masked_fill(F.one_hot(y,len(labels)).bool(),-1e4).max(1).values
                    L=L+.4*F.softplus(rival-can+.5).mean()
            assert torch.isfinite(L);opt.zero_grad();L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step();losses.append(float(L.detach()))
        cal=metric(net,"cal");key=cal["macro_recall"]
        print("CONTRAST_V4_EPOCH",json.dumps(dict(arm=arm,epoch=ep+1,loss=float(np.mean(losses)),cal_macro=key,anchors=anchors)),flush=True)
        if best is None or key>best:best=key;state={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state);item=dict(arm=arm,cal=metric(net,"cal"),dev=metric(net,"dev"),release_approved=False);out.append(item)
    print("CONTRAST_V4_RESULT",json.dumps(item),flush=True)
report=dict(source=REPO,revision=info.sha,license=license,counts=counts,speakers={k:len(v) for k,v in sp.items()},source_symbols=labels,comparisons=out,scope="weak automatic phonetic labels; expanded same source speaker split; no independent natural learner validation; no export or release",release_approved=False)
Path("audit").mkdir(exist_ok=True);Path("audit/contrast.json").write_text(json.dumps(report,indent=2))
print("CONTRAST_V4_TERMINAL",json.dumps(report),flush=True)
