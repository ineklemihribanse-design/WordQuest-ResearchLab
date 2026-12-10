def main():
    import hashlib,io,json,sys,urllib.request,wave,array,concurrent.futures,re,os,tempfile,traceback
    from pathlib import Path
    if "--selftest" in sys.argv:
        import recall70_external_adapt
        print("ADAPTED_CASCADE_IMPORT_OK",flush=True);sys.exit(0)
    os.environ["ENGINE_ARM"]="two-stage"
    OUT=Path(sys.argv[sys.argv.index("--out")+1]);OUT.mkdir(parents=True,exist_ok=True)
    def safe_exception(t,e,tb):
        print("DIRECT_SAFE_ERROR",json.dumps(dict(error_type=t.__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(tb)[-5:]])),flush=True)
    sys.excepthook=safe_exception
    print('DIRECT_STAGE {"stage":"recall70_intake"}',flush=True)
    from collections import Counter
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/speechdata"))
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
    count=Counter();pool=[];used=Counter()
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
    arev=api.model_info(aid).sha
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
    import os,tarfile,requests,cmudict
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from transformers import AutoModel
    from torch import nn
    from torch.nn import functional as F
    arm=os.environ["ENGINE_ARM"];torch.manual_seed(762);rng=np.random.default_rng(762)
    wav=AutoModel.from_pretrained("microsoft/wavlm-base-plus",revision="4c66d4806a428f2e922ccfa1a962776e232d487b",trust_remote_code=False).eval()
    for p in wav.parameters():p.requires_grad=False
    idx={p:i for i,p in enumerate(inventory)};K=len(inventory)
    assert K==39
    # Adapted encoders trained exclusively on external EpaDB fit speakers.
    from recall70_external_adapt import prepare,hidden
    print('DIRECT_STAGE {"stage":"dual_gpu_external_pretrain"}',flush=True)
    with tempfile.TemporaryDirectory(prefix="private-adapt-") as tmp:
        adapted,adapt_reports=prepare(pool,Path(tmp))
    print('DIRECT_STAGE {"stage":"matched_recall70_feature_extraction"}',flush=True)
    def xhidden(pcm):return hidden(adapted,pcm)
    manner=[set("ɑ æ ʌ ɔ aʊ aɪ ɛ ɝ eɪ ɪ i oʊ ɔɪ ʊ u".split()),set("p b t d k g".split()),set("f v θ ð s z ʃ ʒ h".split()),set("tʃ dʒ".split()),set("m n ŋ".split()),set("r l w j".split())]
    assert set.union(*manner)==set(inventory)
    attr=np.array([next(i for i,g in enumerate(manner) if p in g) for p in inventory])
    rows=defaultdict(list);frameX=[];frameY=[];manualX=[];manualY=[];extra=Counter()
    def forced(v,ref):
        if v is None:return {}
        lp,ids,centers,auto,weights=v
        if any(p not in ids for p in ref):return {}
        z,post=posterior(lp,[ids[p] for p in ref])
        if post is None:return {}
        out={}
        for i in range(len(ref)):
            w=post[:,2*i+1]
            if w.sum()>1e-8:out[i]=w/w.sum()
        return out
    def hiddens(pcm):
        x=pcm.astype(np.float32)/32768.
        x=(x-x.mean())/max(float(x.std()),1e-5)
        with torch.inference_mode():
            hs=wav(torch.from_numpy(x[None,:]),output_hidden_states=True).hidden_states
            return torch.cat([hs[6][0],hs[9][0]],dim=-1).numpy()
    def summary(v):
        return np.concatenate([v.mean(0),v.std(0)]).astype(np.float32)
    def extract(part,sp,pcm,ref,slots,weak=False):
        hidden=hiddens(pcm);centers=(199.5+320*np.arange(len(hidden)))/16000
        independent=xhidden(pcm);assert len(independent)==len(hidden) and np.isfinite(independent).all()
        old=infer_slots(pcm,ref);a=a_slots(pcm,ref);allv=[*old,a]
        forceds=[forced(v,ref) for v in allv]
        for i,e,o,start,end in slots:
            if e not in idx or o not in idx:continue
            if part=="fit" and not weak:
                ii=np.flatnonzero((centers>=start)&(centers<end))
                if len(ii):
                    frames=hidden[ii]
                    if arm=="dense-frame":
                        frameX.extend(frames[::max(1,len(frames)//8)]);frameY.extend([idx[o]]*len(frames[::max(1,len(frames)//8)]))
                    if arm in ("manual-spans","retrieval","phonological"):
                        manualX.append(summary(frames));manualY.append(idx[o])
            fs=[];ww=[];candidates=set()
            for j,v in enumerate(allv):
                if v is None:continue
                lp,ids,_,auto,weights=v
                for w in (weights.get(i),forceds[j].get(i)):
                    if w is None or len(w)!=len(hidden):continue
                    ff=features(lp,ids,w)
                    if ff is None:continue
                    ww.append(w);fs.append(ff)
                    candidates.update(inventory[k] for k in np.argsort(ff[3::2])[-4:] if ff[3+2*k]>0)
            if not ww:
                if not weak:rows[part].append(dict(sp=sp,e=e,o=o,z=None))
                continue
            # Keep disagreement information and use broad, contiguous acoustic context.
            w=np.mean(ww,axis=0);w=w/max(1e-9,w.sum())
            c=float(w@np.arange(len(w)));var=float(w@((np.arange(len(w))-c)**2))
            lo=max(0,int(c-max(2,1.5*np.sqrt(var))));hi=min(len(hidden),int(c+max(2,1.5*np.sqrt(var)))+1)
            if hi<=lo:continue
            frames=hidden[lo:hi]
            if weak:
                # LibriSpeech supplies only weak clean labels, accepted only if
                # at least two recognizers rank the canonical phone first.
                votes=[rank(v[3].get(i) if v is not None else None)[0] for v in allv]
                if votes.count(e)<2:continue
            stats=np.stack(fs)
            z=np.concatenate([summary(frames),stats.mean(0),stats.max(0),[np.log1p(len(frames)),np.log1p(var),len(ww)]]).astype(np.float32)
            iv=independent[lo:hi];mid=max(1,(len(iv)+1)//2)
            z2=np.r_[iv.mean(0),iv[len(iv)//2:].mean(0)-iv[:mid].mean(0),local(pcm,w),np.log1p(len(iv)),np.log1p(var)].astype("f")
            assert np.isfinite(z2).all()
            rows[part].append(dict(sp=sp,e=e,o=o,z=z,z2=z2,frames=frames if arm=="dense-frame" else None,ac=summary(frames),cand=sorted(candidates),weak=weak))
            if weak:extra["weak_clean_phones"]+=1
    for part,sp,pcm,ref,truth,events in pool:
        ref=stress_neutral(ref);truth=stress_neutral(truth)
        slots=annotated_slots(events,ref,truth,len(pcm)/16000.)
        if slots is None:continue
        extract(part,sp,pcm,ref,slots)
        extra[part+"_utterances"]+=1
        if extra[part+"_utterances"]%50==0:print("RECALL70_PROGRESS",arm,part,extra[part+"_utterances"],len(rows[part]),flush=True)
    # LibriSpeech: bounded streaming pilot of the already verified private archive.
    # Avoid treating transcripts as ground-truth observed pronunciation.
    if arm=="libri-negative":
        token=os.environ.get("HF_TOKEN");assert token,"HF_TOKEN missing"
        dest="ineklemihribanse-design/SpeechLab-Data";dr=api.dataset_info(dest,token=token).sha
        target="sources/librispeech/train-clean-100/train-clean-100.tar.gz"
        side=json.loads(Path(hf_hub_download(dest,target+".sha256.json",repo_type="dataset",revision=dr,token=token)).read_text())
        assert side["sha256"]=="d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"
        # Full checksum verified at storage time; streaming prefix itself is not
        # represented as a newly verified full download.
        lex=cmudict.dict()
        from huggingface_hub import hf_hub_url
        url=hf_hub_url(dest,target,repo_type="dataset",revision=dr)
        trans={};pending={};spcounts=Counter()
        def read_ref(txt):
            rr=[]
            for word in txt.lower().split():
                ps=lex.get(word,[])
                variants=set()
                for v in ps:
                    try:variants.add(tuple(neutral(normalize(IPA[re.sub(r"[012]$","",p)])) for p in v))
                    except KeyError:continue
                if len(variants)!=1:return None
                rr.extend(next(iter(variants)))
            return rr if 1<=len(rr)<=160 and all(p in idx for p in rr) else None
        def consume(key,buf):
            if key not in trans:return
            sp="libri:"+key.split("-")[0]
            if spcounts[sp]>=30:return
            ref=read_ref(trans.pop(key))
            if ref is None:return
            x,sr=sf.read(io.BytesIO(buf),dtype="float32")
            if sr!=16000 or x.ndim!=1 or not 4000<=len(x)<=128000 or not np.isfinite(x).all():return
            pcm=np.round(np.clip(x,-1,1)*32767).astype(np.int16)
            extract("fit",sp,pcm,ref,[(i,p,p,0.,0.) for i,p in enumerate(ref)],weak=True)
            spcounts[sp]+=1;extra["libri_utterances"]+=1
        with requests.get(url,headers={"Authorization":"Bearer "+token},stream=True,timeout=(30,180)) as resp:
            resp.raise_for_status()
            with tarfile.open(fileobj=resp.raw,mode="r|gz") as tar:
                for m in tar:
                    if not m.isfile() or m.size>10_000_000:continue
                    key=Path(m.name).stem
                    if m.name.endswith(".trans.txt"):
                        for line in tar.extractfile(m).read().decode().splitlines():
                            a=line.split(" ",1)
                            if len(a)==2:trans[a[0]]=a[1]
                        for k in list(pending):
                            if k in trans:consume(k,pending.pop(k))
                    elif m.name.endswith(".flac"):
                        buf=tar.extractfile(m).read()
                        if key in trans:consume(key,buf)
                        elif len(pending)<300:pending[key]=buf
                    if extra["libri_utterances"]>=600:break
        assert extra["weak_clean_phones"]>=100 and len(spcounts)>=3
        extra["libri_speakers"]=len(spcounts)
    assert all(rows.values())
    assert all(not {r["sp"] for r in rows[x]}&{r["sp"] for r in rows[y]} for x,y in (("fit","calibration"),("fit","development"),("calibration","development")))
    fit=[r for r in rows["fit"] if r["z"] is not None]
    assert len(fit)>=100
    sc=StandardScaler().fit(np.stack([r["z"] for r in fit]))
    pc=PCA(n_components=min(96,len(fit)-1),random_state=762,svd_solver="randomized").fit(sc.transform(np.stack([r["z"] for r in fit])))
    def xy(rs):
        ix=[i for i,r in enumerate(rs) if r["z"] is not None]
        if not ix:return ix,np.empty((0,pc.n_components_)),np.empty(0,dtype=int),np.empty(0,dtype=int)
        z=pc.transform(sc.transform(np.stack([rs[i]["z"] for i in ix]))).astype(np.float32)
        return ix,z,np.array([idx[rs[i]["e"]] for i in ix]),np.array([idx[rs[i]["o"]] for i in ix])
    _,X,E,Y=xy(fit)
    D=(E!=Y).astype(int)
    assert D.sum()>=20
    def one(e):return np.eye(K,dtype=np.float32)[e]
    def pad(q,classes):
        out=np.zeros((len(q),K));out[:,np.asarray(classes,dtype=int)]=q;return out
    # Train independent recognition and error detection where appropriate.
    # These are bounded research pilots, not a reproduction of any published model.
    def detect_fit(X,E,D,weights=None):
        model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=3.,random_state=762)
        model.fit(np.column_stack([X,one(E)]),D,sample_weight=weights);return model
    weights=np.where(D==1,4.,1.)
    det=detect_fit(X,E,D,weights)
    obs=LogisticRegression(C=.1,max_iter=500).fit(X,Y)
    trained=[]
    if arm=="dense-frame":
        FX=np.stack(frameX);FY=np.asarray(frameY);assert len(FX)>=500
        fs=StandardScaler().fit(FX);fp=PCA(n_components=96,random_state=762,svd_solver="randomized").fit(fs.transform(FX))
        frame_model=MLPClassifier(hidden_layer_sizes=(128,),alpha=.02,max_iter=35,random_state=762,batch_size=256).fit(fp.transform(fs.transform(FX)),FY)
        trained=frame_model.classes_.tolist()
    elif arm in ("manual-spans","retrieval","phonological"):
        MX=np.stack(manualX);MY=np.asarray(manualY);assert len(MX)>=100
        ms=StandardScaler().fit(MX);mp=PCA(n_components=96,random_state=762,svd_solver="randomized").fit(ms.transform(MX))
        Z=mp.transform(ms.transform(MX)).astype(np.float32)
        if arm=="retrieval":
            Z=Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-8)
            bank={}
            for k in np.unique(MY):
                v=Z[MY==k]
                if len(v)>=5:
                    if len(v)>600:v=v[rng.choice(len(v),600,replace=False)]
                    bank[int(k)]=NearestNeighbors(n_neighbors=min(5,len(v)),metric="cosine",n_jobs=2).fit(v)
            trained=sorted(bank)
        elif arm=="manual-spans":
            man=MLPClassifier(hidden_layer_sizes=(128,64),alpha=.02,max_iter=45,random_state=762,batch_size=128).fit(Z,MY)
            trained=man.classes_.tolist()
        else:
            # Auxiliary manner classification plus observed phone classification.
            class Phono(nn.Module):
                def __init__(self):
                    super().__init__();self.shared=nn.Sequential(nn.Linear(96,128),nn.ReLU(),nn.Dropout(.1));self.phone=nn.Linear(128,K);self.manner=nn.Linear(128,len(manner))
                def forward(self,x):
                    h=self.shared(x);return self.phone(h),self.manner(h)
            man=Phono();opt=torch.optim.AdamW(man.parameters(),lr=.001)
            for ep in range(15):
                for ix in np.array_split(rng.permutation(len(Z)),max(1,len(Z)//128)):
                    xx=torch.from_numpy(Z[ix]);yy=torch.from_numpy(MY[ix]);p,m=man(xx)
                    loss=F.cross_entropy(p,yy)+.4*F.cross_entropy(m,torch.from_numpy(attr[MY[ix]]));opt.zero_grad();loss.backward();opt.step()
            man.eval();trained=np.unique(MY).tolist()
    elif arm=="multitask":
        class Multi(nn.Module):
            def __init__(self):
                super().__init__();self.shared=nn.Sequential(nn.Linear(X.shape[1],128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,64),nn.ReLU());self.phone=nn.Linear(64,K);self.error=nn.Linear(64+K,1)
            def forward(self,x,e):
                h=self.shared(x);return self.phone(h),self.error(torch.cat([h,e],1)).squeeze(1)
        multi=Multi();opt=torch.optim.AdamW(multi.parameters(),lr=.001)
        for ep in range(20):
            for ix in np.array_split(rng.permutation(len(X)),max(1,len(X)//128)):
                xx=torch.from_numpy(X[ix]);ee=torch.from_numpy(one(E[ix]));yy=torch.from_numpy(Y[ix]);dd=torch.from_numpy(D[ix].astype(np.float32))
                p,d=multi(xx,ee);loss=F.cross_entropy(p,yy)+F.binary_cross_entropy_with_logits(d,dd,pos_weight=torch.tensor(4.))
                opt.zero_grad();loss.backward();opt.step()
        multi.eval();trained=np.unique(Y).tolist()
    elif arm=="phone-experts":
        experts={}
        for k in range(K):
            ii=np.flatnonzero(E==k)
            if len(ii)>=30 and D[ii].sum()>=5 and (1-D[ii]).sum()>=10 and len({fit[i]["sp"] for i in ii if D[i]})>=2:
                experts[k]=LogisticRegression(C=.1,max_iter=400,class_weight="balanced").fit(X[ii],D[ii])
        assert experts;trained=sorted(experts)
    elif arm=="nbest":
        # Multiple acoustic hypotheses from all three existing recognizers plus
        # observed classifier alternatives; supervision is exact alternative.
        def cand_items(rs,Z,E):
            xx=[];yy=[];meta=[]
            base=pad(obs.predict_proba(Z),obs.classes_)
            for i,r in enumerate(rs):
                e=E[i]
                cs={idx[p] for p in r["cand"] if p in idx}|set(np.argsort(base[i])[-4:])
                for k in sorted(cs-{e}):
                    xx.append(np.r_[Z[i],one([e])[0],one([k])[0],base[i,e],base[i,k]])
                    yy.append(int(k==idx[r["o"]] and k!=e));meta.append((i,k))
            return np.asarray(xx),np.asarray(yy),meta
        A,B,_=cand_items(fit,X,E);assert B.sum()>=10
        ranker=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=3.,random_state=762).fit(A,B)
    elif arm=="hard-mining":
        # Mine hard clean examples using speaker-held-out predictions (not dev).
        speakers=np.array([r["sp"] for r in fit]);sp=sorted(set(speakers))
        oof=np.zeros(len(X))
        for j in range(4):
            test=np.isin(speakers,sp[j::4]);tr=~test
            model=detect_fit(X[tr],E[tr],D[tr],weights[tr])
            oof[test]=model.predict_proba(np.column_stack([X[test],one(E[test])]))[:,1]
        weights=np.where(D==1,4.+4.*(1-oof),1.+8.*oof)
        det=detect_fit(X,E,D,weights)
    elif arm=="two-stage":
        # Separate detection and exact observed-phone ranking on the known-error
        # fit subset; no true error indicator is supplied at inference.
        error_obs=LogisticRegression(C=.1,max_iter=500).fit(np.column_stack([X[D==1],one(E[D==1])]),Y[D==1])
    def predict(rs):
        ix,Z,e,y=xy(rs);valid=[rs[i] for i in ix]
        out=[None]*len(rs)
        if not ix:return out
        q=pad(obs.predict_proba(Z),obs.classes_)
        d=det.predict_proba(np.column_stack([Z,one(e)]))[:,1]
        if arm=="dense-frame":
            for j,r in enumerate(valid):
                v=fp.transform(fs.transform(r["frames"]));q[j]=pad(frame_model.predict_proba(v),frame_model.classes_).mean(0)
            d=1-q[np.arange(len(e)),e]
        elif arm in ("manual-spans","retrieval","phonological"):
            zz=mp.transform(ms.transform(np.stack([r["ac"] for r in valid]))).astype(np.float32)
            if arm=="retrieval":
                zz=zz/np.maximum(np.linalg.norm(zz,axis=1,keepdims=True),1e-8)
                dd=np.full((len(zz),K),2.)
                for k,m in bank.items():dd[:,k]=m.kneighbors(zz,return_distance=True)[0].mean(1)
                q=np.exp(-8*dd);q/=q.sum(1,keepdims=True)
            elif arm=="manual-spans":q=pad(man.predict_proba(zz),man.classes_)
            else:
                with torch.inference_mode():q=man(torch.from_numpy(zz))[0].softmax(1).numpy()
            d=1-q[np.arange(len(e)),e]
        elif arm=="multitask":
            with torch.inference_mode():
                pp,dd=multi(torch.from_numpy(Z),torch.from_numpy(one(e)));q=pp.softmax(1).numpy();d=dd.sigmoid().numpy()
        elif arm=="phone-experts":
            for k,m in experts.items():
                jj=np.flatnonzero(e==k)
                if len(jj):d[jj]=m.predict_proba(Z[jj])[:,1]
        elif arm=="nbest":
            A,B,meta=cand_items(valid,Z,e);qq=ranker.predict_proba(A)[:,1]
            q=np.zeros_like(q)
            for (i,k),v in zip(meta,qq):q[i,k]=v
            d=q.max(1)
        elif arm=="two-stage":q=pad(error_obs.predict_proba(np.column_stack([Z,one(e)])),error_obs.classes_)
        q=q.copy();q[np.arange(len(e)),e]=-1
        alt=q.argmax(1)
        for j,i in enumerate(ix):
            out[i]=(float(d[j]),inventory[alt[j]],float(max(0,q[j,alt[j]])))
        return out
    def score(rs,p,t,v):
        c=Counter();sp=set()
        for r,h in zip(rs,p):
            error=r["e"]!=r["o"];c["n"]+=1;c["errors"]+=int(error);c["clean"]+=int(not error);c["covered"]+=int(h is not None)
            if h is None or h[0]<t:continue
            c["det_alerts"]+=1;c["det_true"]+=int(error);c["det_clean_false"]+=int(not error)
            if h[2]<v:continue
            c["exact_alerts"]+=1;c["exact_clean_false"]+=int(not error)
            if error and h[1]==r["o"]:c["exact_true"]+=1;sp.add(r["sp"])
        return dict(c,detection_precision=c["det_true"]/max(1,c["det_alerts"]),detection_recall=c["det_true"]/max(1,c["errors"]),detection_clean_false_rate=c["det_clean_false"]/max(1,c["clean"]),exact_precision=c["exact_true"]/max(1,c["exact_alerts"]),exact_recall=c["exact_true"]/max(1,c["errors"]),exact_clean_false_rate=c["exact_clean_false"]/max(1,c["clean"]),exact_speakers=len(sp))
    cal=rows["calibration"];dev=rows["development"];cc=predict(cal);dd=predict(dev)
    # Report high recall frontier separately from student-facing safe exact diagnosis.
    trials=[dict(t=t,v=v,cal=score(cal,cc,t,v)) for t in (0.,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.98,.99) for v in (0.,.2,.4,.6,.8,.9)]
    def select(key,eligible):
        eligible=[a for a in trials if eligible(a["cal"])]
        if not eligible:return None
        a=max(eligible,key=lambda x:key(x["cal"]))
        return dict(a,development=score(dev,dd,a["t"],a["v"]))
    recall70=select(lambda q:(q["detection_precision"],q["detection_recall"]),lambda q:q["detection_recall"]>=.7)
    safe=select(lambda q:(q["exact_recall"],q["exact_precision"]),lambda q:q["exact_precision"]>=.9 and q["exact_clean_false_rate"]<=.0051 and q.get("exact_true",0)>=10 and q["exact_speakers"]>=3)
    frontier=select(lambda q:(q["exact_recall"],q["exact_precision"]),lambda q:q["exact_clean_false_rate"]<=.01 and q.get("exact_true",0)>0)
    report=dict(arm=arm,source=dataset,revision=rev,fit_records=len(fit),fit_errors=int(D.sum()),trained_phones=[inventory[k] for k in trained],counts=dict(extra),cohorts={k:dict(n=len(v),errors=sum(r["e"]!=r["o"] for r in v),covered=sum(r["z"] is not None for r in v),speakers=len({r["sp"] for r in v})) for k,v in rows.items()},candidate_ceiling=score(dev,dd,0.,0.),recall70=recall70,safe_exact=safe,exploratory=frontier,release_approved=False,limitations="Bounded CPU research pilots, not faithful published PER-MDD or CROTTC reproduction. WavLM backbone frozen; trainable heads/classifiers only. Manual times used solely for fit supervision in dense-frame/manual/retrieval/phonological arms. Automatic windows at evaluation. Substitutions only; development repeatedly used, final holdout untouched. LibriSpeech bounded streamed weak clean subset, not full 100-hour training; no model export.")
    Path("recall70-report.json").write_text(json.dumps(dict(report,trials=trials),ensure_ascii=False,indent=2))
    print("RECALL70_RESULT",json.dumps(report,ensure_ascii=False),flush=True)
    from recall70_adapted_verifier import run as cascade_run
    print('DIRECT_STAGE {"stage":"crossfit_cascade"}',flush=True)
    results=cascade_run(rows,inventory,report)
    (OUT/"direct_summary.json").write_text(json.dumps(dict(status="completed",reports=adapt_reports+results,release_approved=False),allow_nan=False))
    
if __name__=='__main__':
    main()
