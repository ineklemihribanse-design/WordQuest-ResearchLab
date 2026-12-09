"""Full native train-clean-100 auxiliary phoneme learning.
Read the checksum-verified archive sequentially, never extract all audio.
Native transcript + CTC teacher consensus yields WEAK identity targets only;
not human-correct pronunciation labels, and not error diagnosis.
All per-record data and weights remain local to runner.
"""
import argparse,collections,hashlib,io,json,re,tarfile,time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch,cmudict
from scipy.special import softmax
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from learner_boundary_experts import PHONES,IDX,align
from scipy.fft import dct

SHA="d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"
PIN="132c3327b3150dc081f14035e1d31adb6db5074a"
GROUPS=[set(s.split()) for s in ["AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW","B D G JH L M N NG R V W Y Z ZH DH","P B T D K G","F V TH DH S Z SH ZH HH","M N NG","CH JH"]]
ATTR=np.array([[p in g for g in GROUPS] for p in PHONES],dtype=int)
def norm(x):return re.sub("[012]$","",x.upper())
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()
def transcript_index(path):
    index={};n=0
    with tarfile.open(path,"r|gz") as tar:
        for m in tar:
            if not m.isfile():continue
            if m.name.endswith(".flac"):n+=1
            if m.name.endswith(".trans.txt"):
                if m.size>2_000_000:raise ValueError("oversize text")
                for line in tar.extractfile(m).read().decode("utf8").splitlines():
                    k,sep,t=line.partition(" ")
                    if not sep or k in index:raise ValueError("bad transcript index")
                    index[k]=t
    assert n==28539 and len(index)==n
    speakers=sorted({k.split("-")[0] for k in index},key=lambda s:hashlib.sha256(("native100-v1:"+s).encode()).digest())
    assert len(speakers)==251
    split={s:("fit" if i<201 else "cal" if i<226 else "dev") for i,s in enumerate(speakers)}
    print("NATIVE_INVENTORY",json.dumps(dict(audio=n,transcripts=len(index),speakers=len(speakers),split_speakers=[201,25,25])),flush=True)
    return index,split
def labels(text,lex):
    ref=[];mask=[]
    for w in text.lower().split():
        v=lex.get(w)
        if not v:return None
        unique=sorted({tuple(norm(p) for p in x) for x in v})
        unique=[x for x in unique if all(p in IDX for p in x)]
        if not unique:return None
        # Use a deterministic candidate, but mask alternative-pronunciation words.
        seq=unique[0];ref.extend(IDX[p] for p in seq);mask.extend([len(unique)==1]*len(seq))
    return (np.array(ref),np.array(mask,dtype=bool)) if 1<=len(ref)<=180 else None

def physical(x,lo,hi):
    # Vectorized five temporal windows; no teacher probabilities in B features.
    p=lo[:,None]+(hi-lo)[:,None]*np.array([.12,.31,.5,.69,.88])
    c=np.rint(p*16000).astype(int);pad=np.pad(x,201)
    ix=c[...,None]+np.arange(400);v=pad[ix+1]
    power=abs(np.fft.rfft((v-.97*pad[ix])*np.hanning(400),512))**2
    groups=np.array_split(np.arange(1,257),16)
    log=np.log(1e-9+np.stack([power[...,i].sum(-1) for i in groups],axis=-1))
    cep=dct(log,type=2,norm="ortho",axis=-1)[...,1:8]
    rms=np.log(np.mean(v*v,axis=-1)+1e-9)
    ac=np.fft.irfft(power,512,axis=-1);period=np.max(ac[...,40:200],axis=-1)/np.maximum(ac[...,0],1e-9)
    zcr=np.mean(np.signbit(v[...,1:])!=np.signbit(v[...,:-1]),axis=-1)
    z=np.concatenate([cep,rms[...,None],period[...,None],zcr[...,None]],axis=-1)
    return np.c_[z.reshape(len(lo),50),np.log(np.maximum(hi-lo,.001))].astype("f")
def model():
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
    stride=1;rec=1
    for k,s in zip(m.config.conv_kernel,m.config.conv_stride):
        rec+=(k-1)*stride;stride*=s
    return ex,m,np.array([ids[p] for p in PHONES]),m.config.pad_token_id,stride,rec
def extract(path,work,max_minutes):
    assert sha(path)==SHA
    index,split=transcript_index(path);lex=cmudict.dict();ex,m,tid,blank,stride,rec=model()
    start=time.monotonic();counts=collections.Counter();buf=[];files=[];speaker_used=collections.defaultdict(set);seen=set();dups=set()
    def flush():
        if not buf:return
        fn=work/f"part-{len(files):04d}.npz"
        np.savez(fn,B=np.concatenate([r[0] for r in buf]),A=np.concatenate([r[1] for r in buf]),Y=np.concatenate([r[2] for r in buf]),S=np.concatenate([r[3] for r in buf]),H=np.concatenate([r[4] for r in buf]))
        files.append(fn);buf.clear()
    with tarfile.open(path,"r|gz") as tar:
        for ent in tar:
            if not ent.isfile() or not ent.name.endswith(".flac"):continue
            if time.monotonic()-start>max_minutes*60:
                counts["time_budget_reached"]=1;break
            counts["attempted"]+=1;k=Path(ent.name).stem;sp=k.split("-")[0];part=split[sp]
            lab=labels(index[k],lex)
            if lab is None:counts["dictionary_reject"]+=1;continue
            y,mask=lab
            if not mask.any():counts["variant_only"]+=1;continue
            if ent.size>8_000_000:counts["size_reject"]+=1;continue
            blob=tar.extractfile(ent).read();h=hashlib.sha256(blob).hexdigest()
            if h in seen:dups.add(h);counts["duplicate"]+=1;continue
            seen.add(h)
            x,sr=sf.read(io.BytesIO(blob),dtype="float32")
            if sr!=16000 or x.ndim!=1 or not 8000<=len(x)<=480000 or not np.isfinite(x).all() or x.std()<1e-4:counts["audio_reject"]+=1;continue
            with torch.inference_mode():
                o=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
            lp=o.logits[0].log_softmax(-1).numpy();hid=o.hidden_states[-1][0].numpy()
            spans=align(lp,tid[y],blank)
            if spans is None:counts["align_reject"]+=1;continue
            centers=(np.arange(len(lp))*stride+(rec-1)/2)/16000
            l=[];r=[];a=[];yy=[]
            for j,ss in enumerate(spans):
                if not mask[j]:counts["variant_masked"]+=1;continue
                # Require unconstrained teacher support; forced labels alone do not establish identity.
                q=lp[ss][:,tid];rawtop=q.argmax(1)
                confidence=float(np.exp(q[:,y[j]]).max())
                if (rawtop==y[j]).mean()<.5 or confidence<.5:counts["teacher_disagreement"]+=1;continue
                lo=max(0,centers[ss[0]]-stride/32000);hi=min(len(x)/16000,centers[ss[-1]]+stride/32000)
                if hi-lo<.018:counts["short"]+=1;continue
                l.append(lo);r.append(hi);a.append(hid[ss].mean(0));yy.append(y[j])
            if not yy:counts["empty"]+=1;continue
            b=physical(x,np.asarray(l),np.asarray(r));a=np.stack(a).astype("f");yy=np.array(yy,dtype=np.int16)
            assert np.isfinite(b).all() and np.isfinite(a).all()
            buf.append((b,a,yy,np.full(len(yy),sp),np.full(len(yy),h)))
            counts["used"]+=1;counts["positions"]+=len(yy);counts["audio_samples"]+=len(x);speaker_used[part].add(sp)
            if len(buf)>=96:flush()
            if counts["used"]%500==0:print("NATIVE_PROGRESS",json.dumps(dict(attempted=counts["attempted"],used=counts["used"],positions=counts["positions"],hours=counts["audio_samples"]/57600000,local_shards=len(files))),flush=True)
    flush();assert files
    print("NATIVE_BANK",json.dumps(dict(audit=counts,shards=len(files),used_speakers={k:len(v) for k,v in speaker_used.items()},scope="weak native identity; all duplicate hashes removed before fitting")),flush=True)
    return files,split,dups

def batches(files,split,dups,part,kind):
    for f in files:
        with np.load(f,allow_pickle=False) as z:
            keep=np.array([split[s]==part for s in z["S"]])&~np.isin(z["H"],list(dups))
            if keep.any():yield z[kind][keep],z["Y"][keep]

def train(files,split,dups,kind):
    # A single pass of fit features estimates normalization; incremental OVR
    # then learns from disk shards. No speaker leakage or whole bank in RAM.
    scaler=StandardScaler();counts=np.zeros(39,dtype=int);fit_n=0
    for X,y in batches(files,split,dups,"fit",kind):
        scaler.partial_fit(X);counts+=np.bincount(y,minlength=39);fit_n+=len(y)
    assert np.all(counts>=8) and fit_n>1000
    clf=SGDClassifier(loss="log_loss",alpha=.0003,average=True,random_state=762)
    # Separate OVR heads plus phonological group auxiliaries for independent B.
    aux=[SGDClassifier(loss="log_loss",alpha=.0003,average=True,random_state=762+i) for i in range(len(GROUPS))] if kind=="B" else []
    rng=np.random.default_rng(762)
    for epoch in range(3):
        for f in rng.permutation(len(files)):
            for X,y in batches([files[f]],split,dups,"fit",kind):
                z=scaler.transform(X).clip(-10,10);w=1/np.sqrt(counts[y]);w*=1/w.mean()
                clf.partial_fit(z,y,classes=np.arange(39),sample_weight=w)
                for j,m in enumerate(aux):m.partial_fit(z,ATTR[y,j],classes=np.arange(2))
        print("NATIVE_EPOCH",json.dumps(dict(arm=kind,epoch=epoch+1,fit_positions=fit_n)),flush=True)
    for part in ("cal","dev"):
        cm=np.zeros((39,39),dtype=np.int64);ca=np.zeros_like(cm);n=0
        for X,y in batches(files,split,dups,part,kind):
            z=scaler.transform(X).clip(-10,10);p=clf.predict_proba(z);top=p.argmax(1);np.add.at(cm,(y,top),1);n+=len(y)
            if aux:
                q=np.stack([m.predict_proba(z)[:,1] for m in aux],axis=1)
                comp=np.exp(np.log(np.clip(np.where(ATTR[None,:,:]>0,q[:,None,:],1-q[:,None,:]),.01,1)).mean(2))
                np.add.at(ca,(y,(p*comp).argmax(1)),1)
        assert n>0
        def metrics(c):
            support=c.sum(1);ok=support>0
            return dict(positions=int(c.sum()),accuracy=float(np.trace(c)/c.sum()),macro_recall=float((c.diagonal()[ok]/support[ok]).mean()),phones_supported=int(ok.sum()))
        print("NATIVE_RESULT",json.dumps(dict(arm=kind,partition=part,identity=metrics(cm),phonological_aux=metrics(ca) if aux else None,release_approved=False,scope="agreement with transcript-conditioned teacher, not pronunciation-error accuracy")),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--work",type=Path,required=True);p.add_argument("--max-minutes",type=int,default=260);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    files,split,dups=extract(a.archive,a.work,a.max_minutes)
    for kind in ("B","A"):train(files,split,dups,kind)
if __name__=="__main__":main()
