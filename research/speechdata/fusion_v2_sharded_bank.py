import hashlib,io,json,sys,urllib.request,wave,array,concurrent.futures,re
from collections import Counter
sys.path.insert(0,"research/speechdata")
from segment_audio import quality
from propose_phones import decode
from annotation_queue import build_queue
from reference_phones import convert, IPA, VOWELS
import numpy as np, onnxruntime as ort
from huggingface_hub import HfApi,hf_hub_download
from pathlib import Path
api=HfApi()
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
brepo="asingingbird/buddy-pronunciation-onnx";brev="bbc37113ff91fdda6b2b1a79f44fbb78bdc4c588"
bpath,bsha=pinned(brepo,brev,"en/v1/model.int8.onnx")
bvp,_=pinned(brepo,brev,"en/v1/vocab.json")
bv=json.loads(bvp.read_text())
assert len(bv)==125 and set(bv.values())==set(range(125))
assert next(k for k,v in bv.items() if v==0) in (" ","_","<pad>","[PAD]","<blank>","[BLANK]")
# Keep all unrecognised output channels as unknown, never drop them.
def normalize(t):
    return t.replace("ː","").replace("ɡ","g").replace("ɹ","r").replace("ʧ","tʃ").replace("ʤ","dʒ")
allowed={normalize(p) for p in ["ɑ","æ","ʌ","ɔ","aʊ","aɪ","b","tʃ","d","ð","ɛ","ɝ","eɪ","f","ɡ","h","ɪ","i","dʒ","k","l","m","n","ŋ","oʊ","ɔɪ","p","ɹ","s","ʃ","t","θ","ʊ","u","v","w","j","z","ʒ","ə","ɚ"]}
qlabels=[None]*44;blabels=[None]*127
qsep={v for k,v in qv.items() if k in (" ","|") and v!=41}
bsep={v for k,v in bv.items() if k in (" ","|") and v!=0}
for k,v in qv.items():
    if normalize(k) in allowed:qlabels[v]=normalize(k)
for k,v in bv.items():
    try:blabels[v]=normalize(convert(k))
    except ValueError:pass
opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
models=[("q4",qsha,ort.InferenceSession(str(qpath),sess_options=opts,providers=["CPUExecutionProvider"]),qlabels,41,qsep),
        ("buddy",bsha,ort.InferenceSession(str(bpath),sess_options=opts,providers=["CPUExecutionProvider"]),blabels,0,bsep)]
channel_counts=Counter();unknown_utterances=Counter();diagnostic_counts=Counter()
def infer(samples,session,labels,blank,sep,name):
    x=np.asarray(samples,dtype=np.float32)/32768.
    if x.var()<1e-9:return None
    x=((x-x.mean())/np.sqrt(x.var()+1e-7))[None,:]
    feed={}
    for v in session.get_inputs():
        if v.name=="input_values" and v.type=="tensor(float)":feed[v.name]=x
        elif v.name=="attention_mask" and v.type in ("tensor(int32)","tensor(int64)"):
            feed[v.name]=np.ones(x.shape,dtype=np.int32 if v.type=="tensor(int32)" else np.int64)
        else:raise ValueError("unsupported input")
    matches=[z for z in session.run(None,feed) if z.ndim==3 and z.shape[0]==1 and z.shape[2]==len(labels)]
    assert len(matches)==1
    raw=matches[0][0]
    path=np.argmax(raw,axis=1)
    collapsed=[int(p) for i,p in enumerate(path) if i==0 or p!=path[i-1]]
    unknown=[v for v in collapsed if v!=blank and v not in sep and labels[v] is None]
    if unknown:
        unknown_utterances[name]+=1
        channel_counts.update(name+":"+str(v) for v in unknown)
    # Diagnostic only: compare folded separator probability with
    # the original greedy decoder, without relabeling unknowns.
    folded=raw.copy()
    if sep:
        folded[:,blank]=np.logaddexp.reduce(folded[:,[blank,*sorted(sep)]],axis=1)
        folded[:,list(sep)]=-1e30
    p=decode(raw,labels,blank,sep)
    q=decode(folded,labels,blank,sep)
    diagnostic_counts[name+":raw_"+("decoded" if p else "abstain")]+=1
    diagnostic_counts[name+":folded_"+("decoded" if q else "abstain")]+=1
    return raw
import pyarrow.parquet as pq
import soundfile as sf
from validate_private_phoneme_manifest import edits
assert bv.get("[PAD]")==124
def stress_neutral(seq):
    return ["ʌ" if p=="ə" else "ɝ" if p=="ɚ" else p for p in seq]
dataset="chikingsley/l2-arctic-manual-v5.0-16k"
rev="b7261545bc4e4a02910e9c85c659eb866e00db7a";info=api.dataset_info(dataset,revision=rev);assert info.sha==rev
assert re.fullmatch(r"[a-f0-9]{40}",rev)
assert getattr(info.card_data,"license",None)=="cc-by-nc-4.0","research license not verified"
files=api.list_repo_files(dataset,repo_type="dataset",revision=rev)
groups={k:[f for f in files if re.search(r"(^|/)"+k+r"-.*[.]parquet$",f)] for k in ("train","validation","test")}
assert all(groups.values()),"expected scripted split shards absent"
# Validate all three partition speaker memberships without decoding
# the train or reserved final-test audio.
speakers_by_split={}
for split,shards in groups.items():
    ids=set()
    for shard in shards:
        pf=pq.ParquetFile(hf_hub_download(dataset,shard,repo_type="dataset",revision=rev))
        for batch in pf.iter_batches(columns=["speaker_id"],batch_size=1024):
            ids.update(str(x["speaker_id"]) for x in batch.to_pylist())
    speakers_by_split[split]=ids
assert all(not speakers_by_split[x]&speakers_by_split[y] for x,y in (("train","validation"),("train","test"),("validation","test")))
count=Counter();pool=[];used=Counter();texts={}
def seq(items):
    if not isinstance(items,list) or not items:raise ValueError("empty")
    return [normalize(IPA[re.sub(r"[012]$","",str(x["phoneme"]))]) for x in items]
def annotated(row):
    # Refuse opaque events omitted by the derivative's normalized
    # sequence fields; do not turn them into deletions.
    events=row["manual_events"]
    if not isinstance(events,list) or not events:return None
    for e in events:
        raw=[str(e.get(k) or "").strip().lower() for k in ("canonical_raw","perceived_raw")]
        if any(re.search(r"\berr\b",v) for v in raw):return None
        for k in ("canonical_phoneme","perceived_phoneme"):
            p=e.get(k)
            if p is not None and re.sub(r"[012]$","",str(p)) not in IPA:return None
    ref=seq(row["canonical_phonemes"]);truth=seq(row["phonemes"])
    if not(0<len(ref)<=160 and 0<len(truth)<=160):return None
    return ref,truth
fit_sp=sorted(speakers_by_split["train"],key=lambda sp:hashlib.sha256(("l2-three-edit-v1:"+sp).encode()).hexdigest())[:8]
cal_sp=speakers_by_split["train"]-set(fit_sp)
assert len(fit_sp)==8 and len(cal_sp)==4
for shard in sorted(groups["train"]+groups["validation"]):
    pf=pq.ParquetFile(hf_hub_download(dataset,shard,repo_type="dataset",revision=rev))
    cols=["speaker_id","utterance_id","subset","audio","phonemes","canonical_phonemes","manual_events"]
    assert set(cols)<=set(pf.schema_arrow.names)
    textcol=next((k for k in ("text","transcript","sentence","transcription","prompt","orthographic_text") if k in pf.schema_arrow.names),None)
    if textcol:cols.append(textcol)
    for batch in pf.iter_batches(columns=cols,batch_size=16):
        for row in batch.to_pylist():
            if row["subset"]!="scripted_manual":continue
            sp=str(row["speaker_id"])
            key=hashlib.sha256(("l2arctic-baseline-v1:"+sp+":"+str(row["utterance_id"])).encode()).hexdigest()
            # Deterministic sampling independent of error labels.
            if int(key[:8],16)%4:continue
            if used[sp]>=(96 if sp in fit_sp else 24):continue
            used[sp]+=1;count["attempted"]+=1
            try:
                pair=annotated(row)
                if pair is None:count["opaque_or_unsupported"]+=1;continue
                x,sr=sf.read(io.BytesIO(row["audio"]["bytes"]),dtype="float32")
                if sr!=16000 or x.ndim!=1 or not np.isfinite(x).all() or not 4000<=len(x)<=128000:count["audio_format_or_length"]+=1;continue
                pcm=np.round(np.clip(x,-1,1)*32767).astype(np.int16)
                if quality(pcm.tolist(),16000)["status"]!="review":count["quality"]+=1;continue
                ref,truth=pair
                part="fit" if sp in fit_sp else "calibration" if sp in cal_sp else "development"
                pool.append((part,sp,pcm,ref,truth,row['manual_events']))
                if textcol and isinstance(row.get(textcol),str):texts[(sp,hashlib.sha256(pcm.tobytes()).hexdigest())]=row[textcol]
            except (ValueError,KeyError,TypeError,RuntimeError):count["invalid_record"]+=1
assert len(pool)>=30 and len({r[1] for r in pool})>=12
from collections import defaultdict
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
kinds=("substitution","deletion","insertion")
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
inventory=sorted({neutral(p) for p in allowed})
def annotated_slots(events,ref,truth,duration):
    out=[];ref_check=[];actual_check=[]
    for event in events:
        e=event.get("canonical_phoneme");o=event.get("perceived_phoneme")
        e=neutral(normalize(IPA[re.sub(r"[012]$","",str(e))])) if e is not None else None
        o=neutral(normalize(IPA[re.sub(r"[012]$","",str(o))])) if o is not None else None
        pos=len(ref_check)
        if e is not None:ref_check.append(e)
        if o is not None:actual_check.append(o)
        if e is None or o is None:continue
        start=float(event["start"]);end=float(event["end"])
        if not np.isfinite([start,end]).all() or not 0<=start<end<=duration+.03:continue
        if end-start<.02:continue
        out.append((pos,e,o,start,end))
    if ref_check!=ref or actual_check!=truth:return None
    return out
def unique_links(ref,pred):
    n,m=len(ref),len(pred)
    a=np.zeros((n+1,m+1),dtype=int);b=np.zeros_like(a)
    a[:,0]=np.arange(n+1);a[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            a[i,j]=min(a[i-1,j]+1,a[i,j-1]+1,a[i-1,j-1]+int(ref[i-1]!=pred[j-1]))
    b[:,m]=np.arange(n,-1,-1);b[n,:]=np.arange(m,-1,-1)
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            b[i,j]=min(b[i+1,j]+1,b[i,j+1]+1,b[i+1,j+1]+int(ref[i]!=pred[j]))
    cost=a[n,m];links={}
    for i in range(n):
        targets=[j for j in range(m) if a[i,j]+int(ref[i]!=pred[j])+b[i+1,j+1]==cost]
        deleted=any(a[i,j]+1+b[i+1,j]==cost for j in range(m+1))
        if len(targets)==1 and not deleted:links[i]=targets[0]
    return links
def features(lp,ids,w):
    # Absolute mass from the original softmax is preserved,
    # with explicit blank and unmodeled-channel mass.
    if lp is None or w is None or not np.isfinite(w).all() or w.sum()<1e-8:return None
    w=w/w.sum();p=np.exp(lp);mean=w@p
    peak=np.max(p[w>w.max()*.15],axis=0)
    result=[1.,float(mean[0]),float(max(0.,1.-mean.sum()))]
    for name in inventory:
        k=ids.get(name)
        result.extend([float(mean[k]),float(peak[k])] if k is not None else [0.,0.])
    return np.asarray(result)
width=3+2*len(inventory)
def combined(parts):
    if not any(p is not None for p in parts):return None
    return np.concatenate([p if p is not None else np.zeros(width) for p in parts])
def infer_slots(pcm,ref):
    out=[]
    for name,sha,model,labels,blank,sep in models:
        blank=124 if name=="buddy" else blank
        raw=infer(pcm,model,labels,blank,sep,name)
        if raw is None:out.append(None);continue
        lp,ids=project(raw,labels,blank,sep)
        # Wav2Vec2 standard 400-sample receptive field and 320 hop.
        # Verify the actual output geometry instead of inventing times.
        if len(lp)!=(len(pcm)-400)//320+1:
            count[name+":frame_geometry_mismatch"]+=1;out.append(None);continue
        centers=(199.5+320*np.arange(len(lp)))/16000.
        pred=decode(raw,labels,blank,sep)
        pred=stress_neutral(pred) if pred else None
        auto={};weights_by_pos={}
        if pred and all(p in ids for p in pred):
            z,post=posterior(lp,[ids[p] for p in pred])
            if post is not None:
                for i,j in unique_links(ref,pred).items():
                    w=np.convolve(post[:,2*j+1],[.15,.7,.15],mode="full")[1:-1]
                    f=features(lp,ids,w)
                    if f is not None:
                        auto[i]=f;weights_by_pos[i]=w/max(1e-9,w.sum())
        out.append((lp,ids,centers,auto,weights_by_pos))
    return out
assert unique_links(["t","t"],["t"])=={}
assert unique_links(["s","i","p"],["s","ɪ","p"])=={0:0,1:1,2:2}
import torch
from transformers import AutoFeatureExtractor, AutoModelForCTC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from scipy.signal import stft
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
aid="facebook/wav2vec2-lv-60-espeak-cv-ft"
arev="ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
assert re.fullmatch(r"[a-f0-9]{40}",arev)
av=json.loads(Path(hf_hub_download(aid,"vocab.json",revision=arev)).read_text())
am=AutoModelForCTC.from_pretrained(aid,revision=arev,trust_remote_code=False).eval()
ax=AutoFeatureExtractor.from_pretrained(aid,revision=arev,trust_remote_code=False)
assert list(am.config.conv_stride)==[5,2,2,2,2,2,2] and list(am.config.conv_kernel)==[10,3,3,3,3,2,2]
aliases={"ɐ":"ʌ","ɜ":"ɝ","ɫ":"l","əʊ":"oʊ","t͡ʃ":"tʃ","d͡ʒ":"dʒ"}
al=[None]*am.config.vocab_size
ab=am.config.pad_token_id
asep={v for k,v in av.items() if k in (" ","|") and v!=ab}
for k,v in av.items():
    p=normalize(k);p=aliases.get(p,p)
    if p in allowed and v!=ab:al[v]=p
def a_slots(pcm,ref):
    x=pcm.astype(np.float32)/32768.
    with torch.inference_mode():
        raw=am(ax(x,sampling_rate=16000,return_tensors="pt").input_values).logits[0].numpy()
    if len(raw)!=(len(pcm)-400)//320+1:return None
    lp,ids=project(raw,al,ab,asep)
    pred=decode(raw,al,ab,asep)
    auto={};weights={}
    pred=stress_neutral(pred) if pred else None
    if pred and all(p in ids for p in pred):
        _,post=posterior(lp,[ids[p] for p in pred])
        if post is not None:
            for i,j in unique_links(ref,pred).items():
                w=post[:,2*j+1]
                if w.sum()>1e-8:
                    f=features(lp,ids,w)
                    if f is not None:auto[i]=f;weights[i]=w/w.sum()
    return lp,ids,(199.5+320*np.arange(len(lp)))/16000.,auto,weights
def local(pcm,w):
    # No canonical phone or expert timestamp is used as input.
    c=int(round(199.5+320*(w@np.arange(len(w)))))
    x=pcm.astype(np.float64)/32768.
    out=[]
    for shift,n in ((0,640),(0,1280),(-480,640),(480,640)):
        ix=np.arange(c+shift-n//2,c+shift+n//2)
        y=np.zeros(n);valid=(ix>=0)&(ix<len(x));y[valid]=x[ix[valid]]
        y/=np.sqrt(np.mean(y*y))+1e-7
        p=np.abs(np.fft.rfft(y*np.hanning(n),n=2048))**2
        edges=np.unique(np.r_[0,np.round(np.geomspace(2,1025,33)).astype(int)])
        z=np.array([p[i:j].sum() for i,j in zip(edges[:-1],edges[1:])]);z/=max(z.sum(),1e-12)
        out.extend(np.log(z+1e-7));out.append(np.mean(y[1:]*y[:-1]<0))
        ac=np.correlate(y,y,"full")[n-1:];out.append(np.max(ac[40:267])/max(ac[0],1e-8))
    return np.asarray(out)
def rank(f):
    if f is None:return None,0.
    scores=f[3::2];j=int(np.argmax(scores))
    return inventory[j],float(scores[j])
import os,math,copy,joblib
from transformers import AutoModel
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from safetensors.torch import load_file,save_file
from safetensors import safe_open
import parselmouth
K=len(inventory);idx={p:i+1 for i,p in enumerate(inventory)};assert K==39
rng=np.random.default_rng(762);torch.manual_seed(762)
adaptation_sp=set(sorted(fit_sp)[:4]);verifier_sp=set(fit_sp)-adaptation_sp
assert len(adaptation_sp)==len(verifier_sp)==4
revision="4c66d4806a428f2e922ccfa1a962776e232d487b"
enc=AutoModel.from_pretrained("microsoft/wavlm-base-plus",revision=revision).eval()
for p in enc.parameters():p.requires_grad=False
class LoRAWeight(nn.Module):
    def __init__(self,w):
        super().__init__();self.A=nn.Parameter(torch.zeros(8,w.shape[1]));self.B=nn.Parameter(torch.zeros(w.shape[0],8))
    def forward(self,w):return w+2*(self.B@self.A)
adapted=AutoModel.from_pretrained("microsoft/wavlm-base-plus",revision=revision).eval()
for p in adapted.parameters():p.requires_grad=False
for layer in adapted.encoder.layers:
    for name in ("q_proj","v_proj"):
        m=getattr(layer.attention,name);parametrize.register_parametrization(m,"weight",LoRAWeight(m.weight))
adapter_path="saved-adapter/lora-expansion-research.safetensors"
with safe_open(adapter_path,framework="pt") as sfp:
    meta=sfp.metadata();assert meta["experiment"]=="stack-r8-e6" and meta["rank"]=="8" and meta["revision"]==revision and json.loads(meta["inventory"])==inventory
weights=load_file(adapter_path);params=dict(adapted.named_parameters());loaded=0
with torch.no_grad():
    for k,v in weights.items():
        if k.startswith("encoder."):
            n=k[len("encoder."):];assert n in params and params[n].shape==v.shape;params[n].copy_(v);loaded+=1
assert loaded==48
ahead=nn.Linear(768,K);ahead.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith("head.")});ahead.eval()
print("FUSION_ADAPTER_LOADED",loaded,meta,flush=True)
def event_labels(events,ref,truth,T):
    o=[];e=[];gold=set();y=np.full(T,-100,dtype=np.int64);can=y.copy();err=y.copy();bound=y.copy()
    times=(199.5+320*np.arange(T))/16000.
    for v in events:
        a=v.get("canonical_phoneme");b=v.get("perceived_phoneme")
        a=neutral(normalize(IPA[re.sub(r"[012]$","",str(a))])) if a is not None else None
        b=neutral(normalize(IPA[re.sub(r"[012]$","",str(b))])) if b is not None else None
        i=len(e)
        if a is not None:e.append(a)
        if b is not None:o.append(b)
        if a is not None and b is None:gold.add(("del",i,"-"))
        elif a is None and b is not None:gold.add(("ins",i,b))
        elif a!=b and a is not None and b is not None:gold.add(("sub",i,b))
        if b in idx:
            try:l=float(v["start"]);r=float(v["end"])
            except (ValueError,TypeError,KeyError):continue
            mask=(times>=l)&(times<r)
            if np.isfinite([l,r]).all() and 0<=l<r:
                y[mask]=idx[b]
                if a in idx:can[mask]=idx[a]
                err[mask]=int(a!=b);bound[mask]=0
                if mask.any():bound[np.flatnonzero(mask)[0]]=1
    if e!=ref or o!=truth:return None
    return gold,y,can,err,bound
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.p=nn.Linear(768,128);self.conv=nn.Conv1d(128,128,5,padding=2);self.obs=nn.Linear(128,K+1);self.can=nn.Linear(128,K+1);self.err=nn.Linear(128,2);self.attr=nn.Linear(128,8);self.bound=nn.Linear(128,2)
    def forward(self,x):
        z=F.gelu(self.p(x));z=F.gelu(self.conv(z.T[None])[0].T+z)
        return self.obs(z),self.can(z),self.err(z),self.attr(z),self.bound(z)
# Multiple independent articulatory attributes. Unknowns excluded.
groups=["ɑ æ ʌ ɔ aʊ aɪ ɛ ɝ eɪ ɪ i oʊ ɔɪ ʊ u","p b t d k g","f v θ ð s z ʃ ʒ h","m n ŋ","tʃ dʒ","b d g v ð z ʒ dʒ m n ŋ r l w j ɑ æ ʌ ɔ aʊ aɪ ɛ ɝ eɪ ɪ i oʊ ɔɪ ʊ u","p b m f v w","t d s z θ ð n l r ʃ ʒ tʃ dʒ"]
at=torch.tensor([[float(p in g.split()) for g in groups] for p in ["<blank>",*inventory]],dtype=torch.float32)
def ce(q,y):
    m=y>=0
    return F.cross_entropy(q[m],y[m]) if m.any() else q.sum()*0
def ctc(q,seq):
    t=torch.tensor([idx[p] for p in seq],dtype=torch.long)
    return F.ctc_loss(q.log_softmax(1)[:,None],t,[len(q)],[len(t)],blank=0,zero_infinity=True)
def scores(lp,seqs):
    lengths=np.array([2*len(q)+1 for q in seqs]);S=int(lengths.max());B=len(seqs)
    states=np.zeros((B,S),dtype=np.int64)
    for i,q in enumerate(seqs):states[i,1:2*len(q):2]=q
    valid=np.arange(S)[None,:]<lengths[:,None];skip=np.zeros_like(valid)
    skip[:,2:]=(states[:,2:]!=0)&(states[:,2:]!=states[:,:-2])
    prev=np.full((B,S),-np.inf,dtype=np.float32);prev[:,0]=0
    for frame in lp.astype(np.float32):
        a=np.full_like(prev,-np.inf);a[:,1:]=prev[:,:-1];b=np.full_like(prev,-np.inf);b[:,2:]=prev[:,:-2]
        prev=frame[states]+np.logaddexp(np.logaddexp(prev,a),np.where(skip,b,-np.inf));prev[~valid]=-np.inf
    a=prev[np.arange(B),lengths-1];b=prev[np.arange(B),np.maximum(0,lengths-2)]
    return np.where(lengths==1,a,np.logaddexp(a,b))
tiny=np.log(np.array([[.2,.7,.1],[.6,.2,.2],[.2,.1,.7]],dtype=np.float32))
assert abs(scores(tiny,[[1,2]])[0]-posterior(tiny,[1,2])[0])<1e-5
def norm(pcm):
    x=pcm.astype(np.float32)/32768.
    return ((x-x.mean())/max(float(x.std()),1e-5)).astype(np.float32)
def raw_feature(pcm):
    x=norm(pcm)
    with torch.inference_mode():
        hs=enc(torch.from_numpy(x[None,:]),output_hidden_states=True).hidden_states
        h=((hs[6][0]+hs[9][0])*.5).numpy().copy()
        z=ahead(adapted(torch.from_numpy(x[None,:])).last_hidden_state[0]).numpy().copy()
    assert len(h)==len(z)==(len(pcm)-400)//320+1
    return h,z
records=defaultdict(list);counts=Counter()
mode=os.environ["BANK_MODE"];part_wanted=os.environ.get("BANK_PART","adapt");shard_index=int(os.environ.get("BANK_INDEX","0"));shard_total=int(os.environ.get("BANK_TOTAL","1"));assert mode in ("prepare","shard") and 0<=shard_index<shard_total
valid_counts=Counter();selected_ids=[]
for part,sp,pcm,ref,truth,events in pool:
    ref=stress_neutral(ref);truth=stress_neutral(truth)
    if any(p not in idx for p in ref+truth):continue
    T=(len(pcm)-400)//320+1;lab=event_labels(events,ref,truth,T)
    if lab is None:continue
    gold,y,can,err,bound=lab
    target=("adapt" if sp in adaptation_sp else "fit") if part=="fit" else part
    ordinal=valid_counts[target];valid_counts[target]+=1
    if target!=part_wanted or ordinal%shard_total!=shard_index:continue
    selected_ids.append(ordinal)
    h,z=raw_feature(pcm)
    records[target].append(dict(sp=sp,ref=ref,truth=truth,gold=gold,y=y,can=can,err=err,bound=bound,h=h,z=z,pcm=pcm))
    counts[target]+=1
    if counts[target]%50==0:print("FUSION_EXTRACT",target,counts[target],flush=True)
assert records[part_wanted] and len(selected_ids)==len(records[part_wanted])
assert all(valid_counts[k]>0 for k in ("adapt","fit","calibration","development"))
assert set(selected_ids)==set(range(shard_index,valid_counts[part_wanted],shard_total))
if mode=="prepare":
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    history=[]
    for ep in range(8):
        net.train();ls=[]
        for i in rng.permutation(len(records["adapt"])):
            r=records["adapt"][i];q,ca,er,ar,bd=net(torch.from_numpy(r["h"]))
            y=torch.from_numpy(r["y"]);c=torch.from_numpy(r["can"]);e=torch.from_numpy(r["err"]);b=torch.from_numpy(r["bound"]);m=y>=0
            loss=ctc(q,r["truth"])+.5*ce(q,y)+.35*ctc(ca,r["ref"])+.35*ce(ca,c)+.7*ce(er,e)+.4*ce(bd,b)
            if m.any():loss+=.3*F.binary_cross_entropy_with_logits(ar[m],at[y[m]])
            if not torch.isfinite(loss):continue
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();ls.append(float(loss.detach()))
        assert len(ls)>=30
        history.append(dict(epoch=ep+1,updates=len(ls),loss=float(np.mean(ls))))
        print("FUSION_AUX_EPOCH",json.dumps(history[-1]),flush=True)
    net.eval()
    save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()},"fusion-canerr-disjoint.safetensors",metadata={"research_only":"true","inventory":json.dumps(inventory,ensure_ascii=False)})
    Path("fusion-aux-report.json").write_text(json.dumps(dict(history=history,counts=dict(valid_counts),adaptation_speakers=sorted(adaptation_sp),verifier_speakers=sorted(verifier_sp),source_sha=os.environ["GITHUB_SHA"]),indent=2))
    print("FUSION_PREPARE_RESULT",json.dumps(dict(history=history,counts=dict(valid_counts))),flush=True)
    sys.exit(0)
net=Net();net.load_state_dict(load_file("fusion-aux/fusion-canerr-disjoint.safetensors"));net.eval()
aux_report=json.loads(Path("fusion-aux/fusion-aux-report.json").read_text());assert aux_report["source_sha"]==os.environ["GITHUB_SHA"] and aux_report["counts"]==dict(valid_counts)
assert aux_report["adaptation_speakers"]==sorted(adaptation_sp) and aux_report["verifier_speakers"]==sorted(verifier_sp)
# Actual raw channel logits: aggregate only modeled channels, preserve
# raw values separately from softmax probabilities.
def raw_project(raw,labels,blank,sep):
    d=defaultdict(list)
    for i,p in enumerate(labels):
        if p is not None and i!=blank and i not in sep:d[neutral(p)].append(i)
    order=sorted(d)
    return np.column_stack([logsumexp(raw[:,[blank,*sorted(sep)]],axis=1)]+[logsumexp(raw[:,d[p]],axis=1) for p in order])
def emissions(r):
    pcm=r["pcm"];ref=r["ref"];out=[]
    for name,sha,model,lab,blank,sep in models:
        blank=124 if name=="buddy" else blank
        raw=infer(pcm,model,lab,blank,sep,name)
        if raw is None:continue
        lp,ids=project(raw,lab,blank,sep)
        if len(lp)==len(r["h"]):out.append((name,lp,ids,raw_project(raw,lab,blank,sep)))
    with torch.inference_mode():
        a=am(ax(pcm.astype(np.float32)/32768.,sampling_rate=16000,return_tensors="pt").input_values).logits[0].numpy()
        q,ca,er,ar,bd=net(torch.from_numpy(r["h"]))
    lp,ids=project(a,al,ab,asep)
    if len(lp)==len(r["h"]):out.append(("a",lp,ids,raw_project(a,al,ab,asep)))
    out.append(("seq",q.log_softmax(1).numpy(),idx,q.numpy()))
    # LoRA is a frame classifier, not a CTC blank model. Never fabricate blank
    # probabilities or run CTC alignment on it.
    return out,ca.softmax(1).numpy(),er.softmax(1).numpy()[:,1],ar.sigmoid().numpy(),bd.softmax(1).numpy()[:,1]
def physical(pcm):
    x=pcm.astype(np.float64)/32768.
    sound=parselmouth.Sound(x,sampling_frequency=16000)
    fm=sound.to_formant_burg(time_step=.01,max_number_of_formants=5,maximum_formant=5500)
    pitch=sound.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
    times=(199.5+320*np.arange((len(x)-400)//320+1))/16000.
    out=[]
    for t in times:
        a=int(t*16000);seg=x[max(0,a-320):min(len(x),a+320)]
        spec=np.abs(np.fft.rfft(seg*np.hanning(len(seg)),n=1024))**2;fr=np.fft.rfftfreq(1024,1/16000)
        mass=max(spec.sum(),1e-10);cent=float((spec*fr).sum()/mass)
        out.append([*(fm.get_value_at_time(i,t) for i in (1,2,3)),pitch.get_value_at_time(t),float(np.sqrt(np.mean(seg**2))),float(np.mean(seg[1:]*seg[:-1]<0)),cent,float(np.sqrt((spec*(fr-cent)**2).sum()/mass)),float(spec[fr>=3000].sum()/mass)])
    return np.nan_to_num(np.asarray(out,dtype=np.float32),nan=0.,posinf=0.,neginf=0.)
def stats(v,w):
    z=w/max(w.sum(),1e-9);m=float(z@v);sel=v[w>=max(w.max()*.2,1e-9)]
    if len(sel)==0:return [m,0.,m,m,0.,0.]
    return [m,float(np.sqrt(z@(v-m)**2)),float(np.quantile(sel,.1)),float(np.quantile(sel,.9)),float(np.mean(sel>0)),float(np.mean(np.abs(np.diff(sel)))) if len(sel)>1 else 0.]
def build(r):
    ref=r["ref"];n=len(ref);T=len(r["h"])
    em,can,err,attr,bound=emissions(r);phys=physical(r["pcm"])
    aa=r["z"];ap=np.exp(aa-logsumexp(aa,axis=1,keepdims=True))
    posts=[];windows=defaultdict(list);cand=defaultdict(set)
    for name,lp,ids,raw in em:
        if any(p not in ids for p in ref):continue
        seq=[ids[p] for p in ref];z,post=posterior(lp,seq)
        if post is None:continue
        posts.append((name,lp,ids,raw,seq,post,z))
        for i in range(n):
            w=post[:,2*i+1]
            if w.sum()>1e-7:windows[("slot",i)].append(w/w.sum())
        for i in range(n+1):
            w=post[:,2*i]
            if w.sum()>1e-7:windows[("gap",i)].append(w/w.sum())
    allgroups=[("slot",i) for i in range(n)]+[("gap",i) for i in range(n+1)]
    for g,i in allgroups:
        # Always include explicit no-error competitor; all 39 alternatives
        # at covered positions, avoiding a candidate-recall ceiling.
        e=ref[i] if g=="slot" else "-"
        a=[("ok",i,e)]+([("del",i,"-")]+[("sub",i,p) for p in inventory if p!=e] if g=="slot" else [("ins",i,p) for p in inventory])
        cand[(g,i)]=a
    feats={};gold=r["gold"]
    for (g,i),opts in cand.items():
        expected=ref[i] if g=="slot" else "-"
        ws=windows.get((g,i),[])
        w=np.mean(ws,axis=0) if ws else np.full(T,1/T)
        w=w/w.sum()
        av=w@ap;cv=w@can;ev=w@err
        ph=w@phys
        for k,j,p in opts:
            d=dict(kind=k,expected=expected,alternative=p,previous=ref[i-1] if i else "<start>",next=ref[i+1] if i+1<n else "<end>",gap=int(g=="gap"),pos=i/max(1,n),aligned=len(ws),err=float(ev),err_std=stats(err,w)[1],boundary=float(w@bound))
            for u,v in enumerate(ph):d["phys"+str(u)]=float(v)
            for u,v in enumerate(w@attr):d["attr"+str(u)]=float(v)
            if expected in idx:d["can_expected"]=float(cv[idx[expected]]);d["lora_expected"]=float(av[idx[expected]-1])
            if p in idx:
                d["lora_alt"]=float(av[idx[p]-1]);d["can_alt"]=float(cv[idx[p]])
                if expected in idx:
                    for u,v in enumerate(stats(aa[:,idx[p]-1]-aa[:,idx[expected]-1],w)):d["lora_temporal"+str(u)]=v
            for name,lp,ids,raw,seq,post,z in posts:
                mw=post[:,2*i+(1 if g=="slot" else 0)]
                if mw.sum()<1e-8:continue
                e=ids.get(expected,0);b=ids.get(p,0)
                if p!="-" and p not in ids:continue
                nw=mw/mw.sum();prob=np.exp(lp)
                d.update({name+"_available":1.,name+"_mass":float(mw.sum()),name+"_exp":float(nw@prob[:,e]),name+"_alt":float(nw@prob[:,b]),name+"_blank":float(nw@prob[:,0]),name+"_raw_exp":float(nw@raw[:,e]),name+"_raw_alt":float(nw@raw[:,b])})
                for u,v in enumerate(stats(raw[:,b]-raw[:,e],mw)):d[name+"_temporal"+str(u)]=v
                for u,v in enumerate(stats(lp[:,b]-lp[:,e],mw)):d[name+"_logprob"+str(u)]=v
            feats[(g,i,k,p)]=d
    # Bounded forward score evidence for the most plausible alternatives
    # by local acoustic probabilities, plus every deletion.
    for name,lp,ids,raw,seq,post,z in posts:
        paths=[];keys=[]
        for (g,i),opts in cand.items():
            candidates=[(k,j,p) for k,j,p in opts if k!="ok" and (p=="-" or p in ids)]
            best=sorted(candidates,key=lambda a:feats[(g,i,a[0],a[2])].get(name+"_alt",-1),reverse=True)[:3]
            if g=="slot" and ("del",i,"-") not in best:best.append(("del",i,"-"))
            for k,j,p in best:
                q=seq[:i]+([] if k=="del" else [ids[p]])+seq[i+(0 if g=="gap" else 1):]
                paths.append(q);keys.append((g,i,k,p))
        if paths:
            for key,v in zip(keys,scores(lp,paths)):
                if np.isfinite(v):feats[key][name+"_ctc_delta"]=float(np.clip(v-z,-100,100))
    out=[]
    for (g,i),opts in cand.items():
        targets=[a for a in gold if a[1]==i and (a[0]=="ins")== (g=="gap")]
        # A single-label ranker cannot represent two distinct insertions in
        # one gap. Count ambiguous groups, exclude from rank training only;
        # keep every distinct gold edit in development recall denominator.
        ambiguous=len(targets)>1
        target=targets[0] if len(targets)==1 else opts[0] if not targets else None
        out.append(dict(g=g,i=i,sp=r["sp"],options=opts,features=[feats[(g,i,k,p)] for k,j,p in opts],target=opts.index(target) if target in opts else -1,ambiguous=ambiguous,gold=targets))
    return out

# Each shard is independent and saved separately. Keep sparse numeric
# rows rather than storing millions of Python dictionaries in the artifact.
from sklearn.feature_extraction import DictVectorizer
groups_out=[]
for i,r in enumerate(records[part_wanted]):
    g=build(r);assert len(g)==2*len(r["ref"])+1 and all(len(x["options"])==40 for x in g)
    groups_out.extend(g)
    if (i+1)%10==0:print("FUSION_SHARD_PROGRESS",part_wanted,shard_index,i+1,len(groups_out),flush=True)
dv=DictVectorizer(sparse=True,dtype=np.float32)
X=dv.fit_transform(d for r in groups_out for d in r.pop("features")).tocsr();X.eliminate_zeros()
assert X.shape[0]==40*len(groups_out) and np.isfinite(X.data).all()
meta=dict(part=part_wanted,index=shard_index,total=shard_total,selected_ids=selected_ids,counts=dict(valid_counts),inventory=inventory,adaptation_speakers=sorted(adaptation_sp),verifier_speakers=sorted(verifier_sp),source_sha=os.environ["GITHUB_SHA"],aux_hash=hashlib.sha256(Path("fusion-aux/fusion-canerr-disjoint.safetensors").read_bytes()).hexdigest(),groups=len(groups_out))
joblib.dump(dict(meta=meta,groups=groups_out,feature_names=dv.get_feature_names_out().tolist(),X=X),"fusion-bank-shard.joblib",compress=3)
Path("fusion-bank-shard.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2))
print("FUSION_SHARD_RESULT",json.dumps(dict(meta,bytes=Path("fusion-bank-shard.joblib").stat().st_size,shape=X.shape,nnz=X.nnz)),flush=True)
