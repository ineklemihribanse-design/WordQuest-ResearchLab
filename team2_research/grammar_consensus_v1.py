"""Consensus V1: matched seven-beam FLAN adaptation with edit voting, held-out acceptance fit and calibration. Research only."""
import collections,difflib,hashlib,json,math,pathlib,re,tempfile
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from v7_source_intake import checked,license_of
from v7_grammar_lapsus import norm
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def words(t):return tuple(re.findall(r"\w+(?:['’]\w+)?|[^\w\s]",t))
def edits(a,b):
    return [(i,j,b[k:l]) for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
def run(work):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    api=HfApi(token=False);repo='morenolq/lapsus';rev='bd5067e0378baa131417cdfd5608bdd2be41d079'
    m=api.dataset_info(repo,revision=rev,files_metadata=True)
    assert license_of(m)=='cc-by-2.0' and not m.private and not m.gated
    fs={s.rfilename:s for s in m.siblings}
    card=checked(repo,rev,fs['README.md'],work).read_text()
    assert 'CC0' in card and 'Apache-2.0' in card
    checked(repo,rev,fs['ATTRIBUTION.md'],work)
    data={k:[] for k in ('rules','rank','cal','dev')};seen_ids=set();seen_text=set();seen_clean=set()
    for split in ('train','validation'):
        shards=[s for s in m.siblings if s.rfilename.startswith('en/') and pathlib.PurePosixPath(s.rfilename).name.startswith(split) and s.rfilename.endswith('.parquet') and isinstance(s.size,int) and 0<s.size<=32*1024**2]
        assert shards
        for s in shards:
            p=checked(repo,rev,s,work)
            for b in pq.ParquetFile(p).iter_batches(batch_size=512,columns=['lang','text','clean_text','source_id','license']):
                for r in b.to_pylist():
                    if r['lang']!='en' or r['license']!='CC0-1.0':continue
                    a,c=words(norm(r['text'])),words(norm(r['clean_text']));sid=str(r['source_id'])
                    if not a or not c or max(len(a),len(c))>64 or sid in seen_ids or a in seen_text or c in seen_clean:continue
                    seen_ids.add(sid);seen_text.add(a);seen_clean.add(c)
                    h=int(hashlib.sha256(' '.join(c).encode()).hexdigest()[:8],16)
                    k=('rules' if h%5!=0 else 'rank') if split=='train' else ('cal' if h%2==0 else 'dev')
                    data[k].append((a,c))
    assert len(data['rules'])>=5000 and len(data['rank'])>=1000 and min(len(data['cal']),len(data['dev']))>=300
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from huggingface_hub import hf_hub_download
    torch.set_num_threads(2);torch.manual_seed(762)
    rng=np.random.default_rng(762)
    repo="google/flan-t5-small";rev="e66514951879c720e656fa5ffb5e52f5ba452c9e"
    meta=api.model_info(repo,revision=rev,files_metadata=True)
    emit(event="V11_SOURCE_METADATA",requested=rev,actual=meta.sha,license=license_of(meta),private=bool(meta.private),gated=bool(meta.gated))
    # A historical model card may not expose license metadata. Only fall back
    # to the current public upstream revision with an explicit Apache license.
    if meta.sha!=rev or license_of(meta)!="apache-2.0":
        meta=api.model_info(repo,files_metadata=True);rev=meta.sha
        emit(event="V11_SOURCE_FALLBACK",revision=rev,license=license_of(meta))
    assert re.fullmatch(r"[0-9a-f]{40}",rev) and meta.sha==rev and license_of(meta)=="apache-2.0" and not meta.private and not meta.gated
    files={s.rfilename:s for s in meta.siblings};paths={}
    def digest(p):
        with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    for n in ("config.json","model.safetensors","tokenizer.json","tokenizer_config.json","special_tokens_map.json","spiece.model","generation_config.json"):
        if n not in files:continue
        s=files[n];assert 0<s.size<512*1024**2
        path=pathlib.Path(hf_hub_download(repo,n,revision=rev,token=False,cache_dir=work))
        assert path.stat().st_size==s.size
        if s.lfs:assert digest(path)==s.lfs.sha256
        else:
            raw=path.read_bytes();assert hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()==s.blob_id
        paths[n]=path
    assert "model.safetensors" in paths and "config.json" in paths
    folder=str(paths["config.json"].parent)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    net=AutoModelForSeq2SeqLM.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True)
    net.eval()
    with torch.inference_mode():
        probe=tok("Correct the English grammar: He go to school.",return_tensors="pt")
        q=net.generate(**probe,max_new_tokens=16,num_beams=2)
        assert q.ndim==2 and q.shape[0]==1 and q.shape[1]>1
    emit(event="V11_GENERATION_SMOKE_OK")
    # Fixed accept-fit split, untouched by generator training. No target or
    # gold candidate enters the decoding process.
    def key(c):return int(hashlib.sha256(("accept:"+" ".join(c)).encode()).hexdigest()[:8],16)
    af=[(a,c) for a,c in data["rank"] if key(c)%3==0]
    train=data["rules"]+[(a,c) for a,c in data["rank"] if key(c)%3!=0]
    assert not {c for a,c in train}&{c for a,c in af+data["cal"]+data["dev"]}
    assert not {a for a,c in train}&{a for a,c in af+data["cal"]+data["dev"]}
    # The existing benchmark normalization tokenizes punctuation into words.
    # Render with conventional spacing; retokenize every output consistently.
    def render(a):
        s=" ".join(a);s=re.sub(r"\s+([.,!?;:%)])",r"\1",s);return s
    def inputs(rows):
        return tok(["Correct the English grammar. Keep the meaning. If already correct, return unchanged: "+render(a) for a,c in rows],padding=True,truncation=True,max_length=160,return_tensors="pt")
    def targets(rows):
        q=tok(text_target=[render(c) for a,c in rows],padding=True,truncation=True,max_length=128,return_tensors="pt").input_ids
        return q.masked_fill(q==tok.pad_token_id,-100)
    def score(rows,p,t):
        tp=fp=fn=valid=vc=oracle=pos=0
        for (a,c,z,f,reach),q in zip(rows,p):
            changed=z!=a and q>=t
            good=a!=c and z==c and changed
            tp+=good;fp+=changed and not good;fn+=(a!=c and not good);pos+=a!=c
            valid+=a==c;vc+=changed and a==c;oracle+=a!=c and reach
        return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=tp/max(1,tp+fp),recall=tp/max(1,pos),valid_false_correction=vc/max(1,valid),candidate_oracle_recall=oracle/max(1,pos),accepted=int(tp+fp))
    from collections import Counter
    def consensus(a,choices,n,minimum):
        # Each distinct hypothesis has one vote; missing hypotheses count as abstentions.
        unique=list(dict.fromkeys(choices[:n]))
        votes=Counter(e for v in unique for e in edits(a,v))
        eligible=[(e,k) for e,k in votes.items() if k>=minimum]
        # Conflicting insertions/replacements at the same boundary are all rejected.
        def conflict(x,y):
            i,j,_=x;u,v,_=y
            return (i==j and u<=i<=v) or (u==v and i<=u<=j) or (max(i,u)<min(j,v))
        safe=[(e,k) for e,k in eligible if not any(e!=other and conflict(e,other) for other,_ in eligible)]
        out=list(a)
        for (i,j,z),_ in sorted(safe,reverse=True,key=lambda v:v[0][0]):out[i:j]=z
        return tuple(out),min((k/n for e,k in safe),default=0.)
    assert consensus(('she','go','home'),[('she','goes','home'),('she','goes','home','today'),('she','goes','home','now')],3,2)[0]==('she','goes','home')
    def predict(rows):
        net.eval();out=[]
        with torch.inference_mode():
            for st in range(0,len(rows),8):
                batch=rows[st:st+8];x=inputs(batch)
                gen=net.generate(**x,num_beams=7,num_return_sequences=7,max_new_tokens=128,early_stopping=True)
                seq=tok.batch_decode(gen,skip_special_tokens=True)
                for j,(a,c) in enumerate(batch):
                    choices=[words(norm(s)) for s in seq[j*7:j*7+7]]
                    choices=[v if v and len(v)<=64 else a for v in choices]
                    out.append((a,c,choices))
                if st and st%240==0:emit(event='consensus_decode',done=st,total=len(rows))
        return out
    def evaluate(name):
        cal,dev=map(predict,(data["cal"],data["dev"]))
        def arm(rows,n,minimum):
            out=[];conf=[]
            for a,c,choices in rows:
                if minimum==0:z,p=choices[0],1.
                else:z,p=consensus(a,choices,n,minimum)
                out.append((a,c,z,[],c in choices[:n] or (z==c and z!=a)));conf.append(p)
            return out,np.asarray(conf)
        def gate(r):return r["precision"]>=.95 and r["recall"]>=.4 and r["valid_false_correction"]<=.02 and r["tp"]>=20
        arms=[(1,0),(3,2),(3,3),(5,3),(5,4),(5,5),(7,4),(7,5),(7,6),(7,7)]
        opts=[]
        for n,m in arms:
            c,p=arm(cal,n,m);d,q=arm(dev,n,m)
            cr=score(c,p,.01);dr=score(d,q,.01)
            opts.append((n,m,cr,dr))
            emit(experiment='grammar_consensus_v1_arm',n=n,min_votes=m,cal=cr,dev=dr,release_eligible=False)
        accepted=[v for v in opts if gate(v[2])]
        best=max(accepted,key=lambda v:v[2]['recall']) if accepted else None
        frontier=[v for v in opts if v[2]['valid_false_correction']<=.02 and v[2]['accepted']>=10]
        front=max(frontier,key=lambda v:(v[2]['recall'],v[2]['precision'])) if frontier else None
        emit(experiment='grammar_consensus_v1',selected=best,frontier=front,quality_gate_pass=bool(best and gate(best[3])),release_eligible=False,scope='same generator correlated beams; no independent judge, synthetic reused dev; no claim of semantic equivalence')
    emit(event="V11_MODEL_READY",revision=rev,train=len(train),accept_fit=len(af),cal=len(data["cal"]),dev=len(data["dev"]),model_sha256=digest(paths["model.safetensors"]))
    # Compare two acceptance arms at each fixed training checkpoint.
    # Frozen V10 is already measured; avoid paying for the same decoding again.
    for param in net.parameters():param.requires_grad=False
    for block in list(net.encoder.block)[-3:]+list(net.decoder.block)[-3:]:
        for param in block.parameters():param.requires_grad=True
    trainable=[p for p in net.parameters() if p.requires_grad]
    assert trainable
    opt=torch.optim.AdamW(trainable,lr=5e-5,weight_decay=.01)
    # CPU-bounded fit, deterministic balanced cap, fixed four epochs, checkpoints at 2 and 4.
    pos=[i for i,(a,c) in enumerate(train) if a!=c];neg=[i for i,(a,c) in enumerate(train) if a==c]
    ix=np.r_[rng.choice(pos,min(len(pos),4500),replace=False),rng.choice(neg,min(len(neg),4500),replace=False)]
    for ep in range(4):
        net.train();total=0.
        order=rng.permutation(ix)
        for st in range(0,len(order),16):
            batch=[train[i] for i in order[st:st+16]];x=inputs(batch);lab=targets(batch)
            loss=net(**x,labels=lab).loss;assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1.);opt.step();total+=float(loss.detach())*len(batch)
            if st and st%800==0:emit(event="V11_TRAIN_PROGRESS",epoch=ep+1,records=st,total=len(order))
        emit(event="V11_EPOCH",epoch=ep+1,loss=total/len(order),fit_records=len(order))
        if ep==3:evaluate('epoch'+str(ep+1))
    emit(status="V11_TERMINAL",comparisons=10,release_eligible=False,scope="normalized synthetic correction, no human evaluation or exported weights")
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as w:run(w)
