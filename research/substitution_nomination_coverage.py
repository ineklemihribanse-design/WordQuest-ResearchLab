import hashlib,io,json,sys,urllib.request,wave,array,concurrent.futures,re
from collections import Counter
sys.path.insert(0,"research/speechdata")
from segment_audio import quality
from propose_phones import decode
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
            if sp in fit_sp:continue # No classifier is fitted in this nomination experiment.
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
assert len(pool)>=30 and len({r[1] for r in pool})>=10
from collections import defaultdict
from scipy.special import logsumexp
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

# Fixed compute/candidate caps; do not tune against development labels.
BUDGETS=(1,3,5,8)
def rank_shortlist(canonical,candidates):
    return sorted(candidates, key=lambda k:(-candidates[k],k)) # one ordered list per utterance

def stats(picked,gold,clean):
    return (len(picked),len(picked & gold),sum(pos in clean for pos,_ in picked))

def targeted_choice(baseline,decoded,votes):
    # At most one new candidate. Never replace the established baseline.
    if set(decoded)!={"q4","buddy"}:return None
    a,b=decoded["q4"],decoded["buddy"]
    candidates=[]
    for (model,i,p),values in votes.items():
        if model!="q4" or (i,p) in baseline or (i in a and i in b and a[i]==b[i]):continue
        if i not in a and i not in b:continue
        other=votes.get(("buddy",i,p))
        if not other:continue
        score=min(max(values),max(other))
        if score<=0:continue
        candidates.append((score,i,p))
    if not candidates:return None
    _,i,p=min(candidates,key=lambda x:(-x[0],x[1],x[2]))
    return i,p

def check():
    canonical=("t","r","i")
    scores={(0,"d"):.5,(0,"θ"):.7,(2,"ɪ"):.1}
    assert rank_shortlist(canonical,scores)==[(0,"θ"),(0,"d"),(2,"ɪ")]
    assert stats(set(scores),{(0,"θ")},{2})==(3,1,1)
    votes={("q4",0,"θ"):[2.0],("buddy",0,"θ"):[1.0],("q4",2,"ɪ"):[9.0],("buddy",2,"ɪ"):[9.0]}
    disagreement={"q4":{0:"t",2:"i"},"buddy":{0:"d",2:"i"}}
    assert targeted_choice(set(),disagreement,votes)==(0,"θ")
    assert targeted_choice({(0,"θ")},disagreement,votes) is None
    assert targeted_choice(set(),{"q4":{0:"t"}},votes) is None
    votes[("buddy",0,"θ")]=[-1.]
    assert targeted_choice(set(),disagreement,votes) is None

def compute(pcm,reference):
    baseline=set()
    decoded={}
    votes=defaultdict(list)
    for name,sha,model,labels,blank,sep in models:
        blank=124 if name=="buddy" else blank
        raw=infer(pcm,model,labels,blank,sep,name)
        if raw is None:continue
        lp,ids=project(raw,labels,blank,sep)
        if len(lp)!=(len(pcm)-400)//320+1:continue
        weights={}
        decoded[name]={}
        pred=decode(raw,labels,blank,sep)
        if pred:
            pred=stress_neutral(pred)
            if all(p in ids for p in pred):
                _,pp=posterior(lp,[ids[p] for p in pred])
                if pp is not None:
                    for i,j in unique_links(reference,pred).items():
                        decoded[name][i]=pred[j]
                        if pred[j]!=reference[i]:baseline.add((i,pred[j]))
                        weights[i]=[pp[:,2*j+1]]
        if all(p in ids for p in reference):
            _,rp=posterior(lp,[ids[p] for p in reference])
            if rp is not None:
                for i,p in enumerate(reference):
                    weights.setdefault(i,[]).append(rp[:,2*i+1])
        for i,list_w in weights.items():
            want=ids.get(reference[i])
            if want is None:continue
            # Confirm position with each automatic/forced topology when available.
            # Compare the local likelihood of each alternate to the intended phone,
            # not raw class probabilities across incompatible models.
            for w in list_w:
                if not np.isfinite(w).all() or w.sum()<1e-8:continue
                w=np.convolve(w,[.15,.7,.15],mode="full")[1:-1]
                w=w/w.sum()
                mass=w @ np.exp(lp)
                choices=[(k,j) for k,j in ids.items() if j!=want]
                choices=sorted(choices,key=lambda x:(-mass[x[1]],x[0]))[:3]
                for k,j in choices:
                    gain=float(np.log(max(1e-10,mass[j]))-np.log(max(1e-10,mass[want])))
                    if np.isfinite(gain):votes[(name,i,k)].append(gain)
    across=defaultdict(list)
    for (name,i,k),x in votes.items():across[(i,k)].append(max(x))
    # Missing second-model support is explicit, not silently treated as confirmation.
    union={event:float(np.mean(v))-(.5 if len(v)==1 else 0.) for event,v in across.items()}
    # Greedy candidates that lack local evidence remain eligible but ranked below acoustic alternates.
    for event in baseline:union.setdefault(event,-30.)
    return baseline,rank_shortlist(reference,union),targeted_choice(baseline,decoded,votes)

def evaluate(rows):
    total_gold=total_clean=0
    speakers=set()
    counts=defaultdict(Counter)
    rows_used=0
    for _,sp,pcm,ref,truth,events in rows:
        ref,truth=stress_neutral(ref),stress_neutral(truth)
        slots=annotated_slots(events,ref,truth,len(pcm)/16000.)
        if slots is None:continue
        gold={(i,o) for i,e,o,_,_ in slots if e!=o and e in inventory and o in inventory}
        clean={i for i,e,o,_,_ in slots if e==o and e in inventory}
        known={i for i,_,_,_,_ in slots}
        # Never pass slot annotations or labels into candidate generation.
        base,ordered,targeted=compute(pcm,ref)
        rows_used+=1;speakers.add(sp);total_gold+=len(gold);total_clean+=len(clean)
        arms={"greedy":base, "expanded_equal_budget":set(ordered[:len(base)])}
        arms.update({"greedy_plus_"+str(k):base|set([x for x in ordered if x not in base][:k]) for k in BUDGETS})
        arms["greedy_plus_disagreement"]=base|({targeted} if targeted is not None else set())
        arms["same_rows_plus_unrestricted"]=base|set([x for x in ordered if x not in base][:int(targeted is not None)])
        for k,picks in arms.items():
            n,h,noise=stats(picks,gold,clean)
            counts[k].update(dict(nominated=n,covered=h,clean_candidates=noise,
                                  unknown_candidates=sum(pos not in known for pos,_ in picks),
                                  clean_slots_touched=len({i for i,_ in picks if i in clean})))
    assert total_gold>0 and rows_used>=30
    return dict(gold=total_gold,clean=total_clean,utterances=rows_used,speakers=len(speakers),
                arms={k:dict(v,coverage=v["covered"]/total_gold) for k,v in counts.items()})

check()
import time
started=time.perf_counter()
out={split:evaluate([r for r in pool if r[0]==split]) for split in ("calibration","development")}
print("Q4_BUDDY_NOMINATION_RESULT",json.dumps(dict(results=out,seconds=time.perf_counter()-started,
    dataset=dataset,revision=rev,release_approved=False,limitations="Research-only. Reused development speakers. Substitution nomination at fixed budgets, not learner alerts. No reference time annotations used by candidate generation. No Turkish-L1 validation.")),flush=True)
