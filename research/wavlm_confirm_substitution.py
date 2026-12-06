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
            if used[sp]>=24:continue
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
import torch
from transformers import WavLMModel
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
model_repo="microsoft/wavlm-base-plus"
wavlm_rev="4c66d4806a428f2e922ccfa1a962776e232d487b"
model_info=api.model_info(model_repo,revision=wavlm_rev,files_metadata=True)
assert model_info.sha==wavlm_rev
assert re.fullmatch(r"[a-f0-9]{40}",wavlm_rev)
# Load from immutable revision; no repository code execution.
ssl=WavLMModel.from_pretrained(model_repo,revision=wavlm_rev,trust_remote_code=False).eval()
assert list(ssl.config.conv_stride)==[5,2,2,2,2,2,2] and list(ssl.config.conv_kernel)==[10,3,3,3,3,2,2]
print("WAVLM_PROVENANCE",json.dumps(dict(repo=model_repo,revision=wavlm_rev,layers=[6],license=getattr(model_info.card_data,"license",None))),flush=True)
def ssl_frames(pcm):
    x=pcm.astype(np.float32)/32768.
    x=(x-x.mean())/np.sqrt(x.var()+1e-7)
    with torch.inference_mode():out=ssl(torch.from_numpy(x)[None,:],output_hidden_states=True)
    layers={i:out.hidden_states[i][0].cpu().numpy() for i in (6,)}
    assert all(z.shape==(len(x[400:])//320+1,768) and np.isfinite(z).all() for z in layers.values())
    return layers
def pooled_ssl(layers,w):
    if w is None or w.sum()<1e-8:return None
    w=w/w.sum()
    # Pool fixed layers separately; train-only selection follows.
    return {i:(w@x).astype(np.float32) for i,x in layers.items()}

# Actual annotated intervals are used only for supervised training
# and the diagnostic oracle arm; never for automatic slot features.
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
        auto={};weights_by_pos={};proposed={}
        if pred and all(p in ids for p in pred):
            z,post=posterior(lp,[ids[p] for p in pred])
            if post is not None:
                for i,j in unique_links(ref,pred).items():
                    proposed[i]=pred[j]
                    w=np.convolve(post[:,2*j+1],[.15,.7,.15],mode="full")[1:-1]
                    f=features(lp,ids,w)
                    if f is not None:
                        auto[i]=f;weights_by_pos[i]=w/max(1e-9,w.sum())
        out.append((lp,ids,centers,auto,weights_by_pos,proposed))
    return out
assert unique_links(["t","t"],["t"])=={}
assert unique_links(["s","i","p"],["s","ɪ","p"])=={0:0,1:1,2:2}
data=defaultdict(list);emb=defaultdict(list);proposals=defaultdict(list)
for part,sp,pcm,ref,truth,events in pool:
    ref=stress_neutral(ref);truth=stress_neutral(truth)
    slots=annotated_slots(events,ref,truth,len(pcm)/16000.)
    if slots is None:count["event_sequence_mismatch"]+=1;continue
    acoustic=infer_slots(pcm,ref)
    layers=ssl_frames(pcm)
    ssl_centers=(199.5+320*np.arange(len(layers[6])))/16000.
    # Buddy/ Q4 observed-slot posterior weights must be derived from the decoder, not the oracle.
    aw={}
    for record in acoustic:
        if record is None:continue
        for pos,w in record[4].items():aw.setdefault(pos,[]).append(w)
    for i,e,o,start,end in slots:
        if o not in inventory or e not in inventory:continue
        oracle=[];auto=[]
        for record in acoustic:
            if record is None:oracle.append(None);auto.append(None);continue
            lp,ids,centers,automatic,_,_=record
            # Expert interval only: oracle for root cause analysis.
            w=((centers>=start)&(centers<=end)).astype(float)
            if not w.any():
                nearest=int(np.argmin(abs(centers-(start+end)/2)))
                if abs(centers[nearest]-(start+end)/2)<=.012:w[nearest]=1.
            oracle.append(features(lp,ids,w))
            auto.append(automatic.get(i))
        data[part].append((sp,e,o,combined(oracle),combined(auto)))
        proposals[part].append({record[5][i] for record in acoustic if record is not None and i in record[5] and record[5][i]!=e})
        w=((ssl_centers>=start)&(ssl_centers<=end)).astype(float)
        if not w.any():
            nearest=int(np.argmin(abs(ssl_centers-(start+end)/2)))
            if abs(ssl_centers[nearest]-(start+end)/2)<=.012:w[nearest]=1.
        candidates=[q for q in aw.get(i,[]) if len(q)==len(w)]
        # Average only available model-specific posterior windows.
        auto_w=np.mean(candidates,axis=0) if candidates else None
        emb[part].append((sp,e,o,pooled_ssl(layers,w),pooled_ssl(layers,auto_w)))

assert set(data)=={"fit","calibration","development"}
assert all(not {r[0] for r in data[x]}&{r[0] for r in data[y]} for x,y in (("fit","calibration"),("fit","development"),("calibration","development")))

# Both classifiers use only fit speakers. WavLM never creates a candidate,
# chooses its position, or changes its identity. It only vetoes an existing
# classifier-ranked candidate in the set proposed by either decoder.
from sklearn.decomposition import PCA

def train(rows,features,pca=False):
    assert len(rows)>=100
    counts=Counter(r[2] for r in rows)
    speakers=Counter(r[0] for r in rows)
    w=np.array([1/(np.sqrt(counts[r[2]])*speakers[r[0]]) for r in rows])
    steps=[StandardScaler()]
    if pca:steps.append(PCA(n_components=96,random_state=762))
    steps.append(LogisticRegression(C=.01,max_iter=500,random_state=762))
    model=make_pipeline(*steps)
    model.fit(features,[r[2] for r in rows],logisticregression__sample_weight=w/w.mean())
    return model

fit=[r for r in data["fit"] if r[4] is not None]
ctc=train(fit,np.stack([r[4] for r in fit]))
fit=[r for r in emb["fit"] if r[4] is not None]
second=train(fit,np.stack([r[4][6] for r in fit]),pca=True)

def scores(part):
    rows=data[part]; embeddings=emb[part]; candidates=proposals[part]
    assert len(rows)==len(embeddings)==len(candidates)
    pred={}
    inds=[i for i,r in enumerate(rows) if r[4] is not None and candidates[i]]
    if inds:
        for i,p in zip(inds,ctc.predict_proba(np.stack([rows[i][4] for i in inds]))):
            d=dict(zip(ctc.classes_,map(float,p)))
            alt=max(sorted(candidates[i]),key=lambda x:d.get(x,0.0))
            pred[i]=(alt,d.get(alt,0.0)-d.get(rows[i][1],0.0))
    alt_score={}
    valid=[i for i in pred if embeddings[i][4] is not None]
    if valid:
        for i,p in zip(valid,second.predict_proba(np.stack([embeddings[i][4][6] for i in valid]))):
            d=dict(zip(second.classes_,map(float,p)))
            # Both identities must exist in the learned vocabulary. Missing
            # evidence does not count as agreement with an alternative.
            alt,e=pred[i][0],rows[i][1]
            if alt in d and e in d:alt_score[i]=d[alt]-d[e]
    return [(sp,e,o,pred.get(i),alt_score.get(i),o in candidates[i]) for i,(sp,e,o,_,_) in enumerate(rows)]

def measure(rows,min_ctc,min_wavlm):
    gold=clean=tp=fp=clean_fp=covered=0;hit=set()
    for sp,e,o,p,s,candidate in rows:
        gold+=int(e!=o);clean+=int(e==o);covered+=int(e!=o and candidate)
        if p is None or p[1]<min_ctc:continue
        if min_wavlm is not None and (s is None or s<min_wavlm):continue
        if p[0]==o and e!=o:
            tp+=1;hit.add(sp)
        else:
            fp+=1;clean_fp+=int(e==o)
    return dict(gold=gold,clean=clean,exact=tp,false_alerts=fp,
                clean_false_alerts=clean_fp,hit_speakers=len(hit),
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/gold if gold else None,
                clean_rate=clean_fp/clean if clean else None,candidate_covered=covered)

assert measure([("a","t","t",("d",.7),.1,False)],.1,.2)["false_alerts"]==0
assert measure([("a","t","d",("d",.7),None,True)],.1,.0)["exact"]==0
assert measure([("a","t","d",("d",.7),.2,True)],.1,.0)["exact"]==1
cal=scores("calibration");dev=scores("development")
grid_ctc=(.0,.05,.10,.15,.20,.30,.45,.60,.80)
grid_wavlm=(.0,.025,.05,.10,.20,.35,.50,.70)
def select(thresholds):
    arms=[(a,b,measure(cal,a,b)) for a,b in thresholds]
    passing=[(a,b,r) for a,b,r in arms if r["exact"]>=10 and r["hit_speakers"]>=3
             and r["precision"]>=.90 and r["clean_rate"] is not None and r["clean_rate"]<=.05]
    if not passing:return dict(status="no_threshold_passed",calibration_arms=arms)
    a,b,r=max(passing,key=lambda x:(x[2]["exact"],x[2]["precision"],-x[2]["clean_false_alerts"]))
    return dict(status="research_threshold_passed_calibration",ctc=a,wavlm=b,calibration=r,
                development=measure(dev,a,b))
fixed=dict(ctc=measure(dev,.10,None),confirmation=measure(dev,.10,.05))
print("WAVLM_CONFIRMATION_RESULT",json.dumps(dict(baseline=select([(a,None) for a in grid_ctc]),
    confirmation=select([(a,b) for a in grid_ctc for b in grid_wavlm]),fixed_development=fixed,
    cohorts={k:len({r[0] for r in v}) for k,v in data.items()},data_revision=rev,
    wavlm_revision=wavlm_rev,release_approved=False,
    limitation="Research-only CC BY-NC, reused development split; no reserved final-test audio read, no Turkish or Android validation.")),flush=True)
