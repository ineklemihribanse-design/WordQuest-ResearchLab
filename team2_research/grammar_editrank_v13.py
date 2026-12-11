"""V13 actual seven-beam candidates, nonlinear and sparse edit-context acceptance."""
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
    # Actual generator mistakes, not handcrafted negative candidates.
    # Independent ranking fit: no gold injected into any candidate pool.
    from transformers import AutoModel
    from nextgen_candidate_admission import verified
    erepo='intfloat/multilingual-e5-small';erev='614241f622f53c4eeff9890bdc4f31cfecc418b3'
    em=api.model_info(erepo,revision=erev,files_metadata=True)
    assert em.sha==erev and license_of(em)=='mit' and not em.gated and not em.private
    ens=[v.rfilename for v in em.siblings if v.rfilename in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model')]
    epths={n:verified(erepo,em,n,work,512*1024**2) for n in ens}
    etok=AutoTokenizer.from_pretrained(epths['config.json'].parent,trust_remote_code=False,local_files_only=True)
    enc=AutoModel.from_pretrained(epths['config.json'].parent,trust_remote_code=False,local_files_only=True,use_safetensors=True).eval()
    def protected(a,b):
        # Only veto high-risk changes to numbers, negation and explicit
        # directional/time anchors; not proof of semantic equivalence.
        rx=re.compile(r"^(?:\d+(?:[.,]\d+)?|not|never|no|before|after|always|left|right)$",re.I)
        return tuple(w.lower() for w in a if rx.fullmatch(w))==tuple(w.lower() for w in b if rx.fullmatch(w))
    def predict(rows):
        net.eval();out=[]
        with torch.inference_mode():
            for st in range(0,len(rows),8):
                batch=rows[st:st+8];x=inputs(batch)
                gen=net.generate(**x,num_beams=7,num_return_sequences=7,max_new_tokens=128,return_dict_in_generate=True,output_scores=True,early_stopping=True)
                decoded=tok.batch_decode(gen.sequences,skip_special_tokens=True)
                groups=[]
                for j,(a,c) in enumerate(batch):
                    cand=[]
                    for q in decoded[j*7:j*7+7]:
                        v=words(norm(q))
                        if v and len(v)<=64 and v!=a and v not in cand:cand.append(v)
                    groups.append([a]+cand)
                flat=[(j,v) for j,g in enumerate(groups) for v in g]
                ix=torch.tensor([j for j,v in flat],dtype=torch.long)
                labels=tok(text_target=[render(v) for j,v in flat],padding=True,truncation=True,max_length=128,return_tensors="pt").input_ids
                mask=labels!=tok.pad_token_id
                logits=net(input_ids=x.input_ids[ix],attention_mask=x.attention_mask[ix],labels=labels.masked_fill(~mask,-100)).logits
                lp=logits.log_softmax(-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1)
                vals=((lp*mask).sum(-1)/mask.sum(-1).clamp(min=1)).numpy()
                ctx=etok(['query: '+render(batch[j][0]) for j,v in flat],['passage: '+render(v) for j,v in flat],padding=True,truncation=True,max_length=160,return_tensors='pt')
                h=enc(**ctx).last_hidden_state;mm=ctx.attention_mask.unsqueeze(-1)
                emb=torch.nn.functional.normalize((h*mm).sum(1)/mm.sum(1).clamp(min=1),dim=-1).numpy()
                at=0
                for j,(a,c) in enumerate(batch):
                    g=groups[j];ls=vals[at:at+len(g)];es=emb[at:at+len(g)];at+=len(g)
                    candidates=[]
                    for k,v in enumerate(g[1:],1):
                        delta=edits(a,v);other=[q for i,q in enumerate(ls[1:],1) if i!=k]
                        surface=[float(ls[k]),float(ls[0]),float(ls[k]-ls[0]),float(ls[k]-max(other,default=ls[0])),len(a),len(v)-len(a),len(delta),sum(j-i for i,j,z in delta),sum(len(z) for i,j,z in delta),float(difflib.SequenceMatcher(None,a,v,autojunk=False).ratio()),k,len(g),float(protected(a,v))]
                        candidates.append((v,surface,np.r_[surface,es[k],es[k]-es[0]],protected(a,v)))
                    out.append((a,c,candidates))
                if st and st%240==0:emit(event='editrank_decode_progress',done=st,total=len(rows))
        return out
    def evaluate(name):
        from sklearn.feature_extraction import FeatureHasher
        from scipy.sparse import hstack,csr_matrix
        fit,cal,dev=map(predict,(af,data["cal"],data["dev"]))
        def local(a,b):
            f=collections.Counter()
            for i,j,z in edits(a,b):
                old=a[i:j];left=a[max(0,i-2):i];right=a[j:j+2]
                def form(seq):return ' '.join(w.lower() for w in seq) or '<empty>'
                f['edit:'+form(old)+'>'+form(z)]+=1
                f['shape:'+str(len(old))+'>'+str(len(z))]+=1
                f['left:'+form(left)+'|'+form(old)+'>'+form(z)]+=1
                f['right:'+form(right)+'|'+form(old)+'>'+form(z)]+=1
                for w in old:f['old-suffix:'+w.lower()[-3:]]+=1
                for w in z:f['new-suffix:'+w.lower()[-3:]]+=1
            return dict(f)
        hasher=FeatureHasher(n_features=2**15,input_type='dict',alternate_sign=False)
        def flatten(rows):return [(a,c,v) for a,c,vs in rows for v in vs]
        def surface(rr):return np.asarray([v[1] for a,c,v in rr])
        F=flatten(fit);Y=np.asarray([a!=c and v[0]==c for a,c,v in F]);assert Y.any() and (~Y).any()
        scaler=StandardScaler().fit(surface(F))
        def features(rr,kind):
            z=scaler.transform(surface(rr))
            return hstack([csr_matrix(z),hasher.transform([local(a,v[0]) for a,c,v in rr])],format='csr') if kind=='local' else z
        def choose(rows,model,kind,veto):
            flat=flatten(rows)
            ps=model.predict_proba(features(flat,kind))[:,1] if flat else np.zeros(0)
            at=0;out=[];p=[];margins=[]
            for a,c,vs in rows:
                pv=ps[at:at+len(vs)];at+=len(vs)
                keep=[(v,float(p)) for v,p in zip(vs,pv) if not veto or v[3]]
                reach=any(v[0]==c for v in vs)
                if not keep:out.append((a,c,a,[],reach));p.append(0.);margins.append(0.);continue
                keep.sort(key=lambda z:z[1],reverse=True)
                v,prob=keep[0];margin=prob-(keep[1][1] if len(keep)>1 else 0.)
                out.append((a,c,v[0],[],reach));p.append(prob);margins.append(margin)
            return out,np.asarray(p),np.asarray(margins)
        def gate(r):return r["precision"]>=.95 and r["recall"]>=.4 and r["valid_false_correction"]<=.02 and r["tp"]>=20
        for arm,kind,veto in [('surface_lr','surface',False),('surface_hgb','surface',True),('local_edit_lr','local',True)]:
            model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,l2_regularization=2.,random_state=762) if arm=='surface_hgb' else LogisticRegression(C=.5,max_iter=500,random_state=762)
            model.fit(features(F,kind),Y)
            C,cp,cm=choose(cal,model,kind,veto);D,dp,dm=choose(dev,model,kind,veto)
            opts=[]
            for margin in (0.,.025,.05,.10,.20):
                pp=np.where(cm>=margin,cp,0.)
                for t in np.unique(np.r_[.001,cp[cp>0],1.01]):
                    opts.append((float(t),margin,score(C,pp,t)))
            ok=[v for v in opts if gate(v[2])]
            t,m,cr=max(ok,key=lambda v:(v[2]['recall'],v[2]['precision'])) if ok else (1.01,0.,score(C,cp,1.01))
            dr=score(D,np.where(dm>=m,dp,0.),t)
            front=[v for v in opts if v[2]['valid_false_correction']<=.02 and v[2]['accepted']>=10]
            q=max(front,key=lambda v:(v[2]['recall'],v[2]['precision'])) if front else None
            strict=[v for v in front if v[2]['precision']>=.95]
            best_strict=max(strict,key=lambda v:v[2]['recall']) if strict else None
            def desc(v):return None if v is None else dict(threshold=v[0],margin=v[1],cal=v[2],dev=score(D,np.where(dm>=v[1],dp,0.),v[0]))
            emit(experiment='grammar_editrank_v13',arm=arm,fit_candidates=len(Y),fit_gold=int(Y.sum()),threshold=t,margin=m,cal=cr,dev=dr,frontier=desc(q),precision95_frontier=desc(best_strict),quality_gate=bool(ok and gate(dr)),release_eligible=False,scope='actual seven-beam candidates, independent rank fit, reused synthetic calibration/dev; no human semantic or independent learner acceptance')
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
    emit(status="V13_TERMINAL",comparisons=3,release_eligible=False,scope="normalized synthetic correction, no human evaluation or exported weights")
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as w:run(w)
