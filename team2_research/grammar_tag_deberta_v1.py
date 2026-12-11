"""GrammarLab 2 pilot: GECToR-inspired token edit classification and independent DeBERTa actual-candidate verifier. Not official GECToR weights."""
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
    from transformers import AutoModel,AutoTokenizer
    from nextgen_candidate_admission import verified
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.linear_model import LogisticRegression
    from collections import Counter
    torch.manual_seed(762);torch.set_num_threads(2)
    rng=np.random.default_rng(762)
    def labels(a,c):
        y=['KEEP']*(len(a)+1)
        for i,j,z in edits(a,c):
            if j-i==1 and not z:y[i]='DELETE'
            elif j-i==1 and len(z)==1:y[i]='REPLACE:'+z[0]
            elif i==j and len(z)==1:y[i]='INSERT:'+z[0]
            else:return None
        return y
    def feat(a,i):
        def w(k):return a[k].lower() if 0<=k<len(a) else '<boundary>'
        x=w(i)
        return {'w:'+x:1,'prev:'+w(i-1):1,'next:'+w(i+1):1,'pair:'+w(i-1)+' '+x:1,'right:'+x+' '+w(i+1):1,'outer:'+w(i-1)+' '+w(i+1):1,'suffix:'+x[-3:]:1,'prefix:'+x[:3]:1,'position_end:'+str(i==len(a)):1}
    train=data['rules'];freq=Counter(t for a,c in train for t in (labels(a,c) or []) if t!='KEEP')
    classes={'KEEP'}|{t for t,n in freq.items() if n>=8}
    rows=[];ys=[]
    for k in rng.permutation(len(train)):
        a,c=train[k];y=labels(a,c)
        if y is None or any(t not in classes for t in y):continue
        for j,t in enumerate(y):
            if t=='KEEP' and rng.random()>.20:continue
            rows.append(feat(a,j));ys.append(t)
        if len(rows)>=80000:break
    assert len(set(ys))>=3
    hv=FeatureHasher(n_features=2**17,input_type='dict',alternate_sign=False)
    tag=LogisticRegression(max_iter=200,C=1.,random_state=762).fit(hv.transform(rows),ys)
    del rows,ys
    protected=re.compile(r'^(?:\d+(?:[.,]\d+)?|not|never|no|before|after|always|left|right)$',re.I)
    def anchor(a):return tuple(t for t in a if protected.fullmatch(t))
    def proposals(a):
        ps=tag.predict_proba(hv.transform([feat(a,j) for j in range(len(a)+1)]))
        out={}
        for j,pp in enumerate(ps):
            keep=float(pp[np.flatnonzero(tag.classes_=='KEEP')[0]])
            for k in np.argsort(pp)[-3:]:
                t=tag.classes_[k]
                if t=='KEEP':continue
                if t=='DELETE' and j<len(a):v=a[:j]+a[j+1:]
                elif t.startswith('REPLACE:') and j<len(a):v=a[:j]+(t.split(':',1)[1],)+a[j+1:]
                elif t.startswith('INSERT:'):v=a[:j]+(t.split(':',1)[1],)+a[j:]
                else:continue
                if not v or v==a or anchor(a)!=anchor(v):continue
                val=float(pp[k]);features=[val,keep,val-keep,float(j)/max(1,len(a)),len(a),len(v)-len(a)]
                if v not in out or val>out[v][0]:out[v]=features
        return sorted(out.items(),key=lambda z:z[1][0],reverse=True)[:4]
    # Frozen encoder verified by explicit revision and file hashes. Training
    # a binary ranker only on rank partition, not gold-injected proposals.
    repo='microsoft/deberta-v3-small';rev='a59be8aa63396e73dbb45a1487e4cde4be98bfa4'
    meta=api.model_info(repo,revision=rev,files_metadata=True)
    assert meta.sha==rev and license_of(meta)=='mit' and not meta.gated and not meta.private
    names=[z.rfilename for z in meta.siblings if z.rfilename in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','spm.model')]
    assert {'config.json','model.safetensors','spm.model'}<=set(names)
    paths={n:verified(repo,meta,n,work,512*1024**2) for n in names}
    folder=paths['config.json'].parent
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_fast=False)
    enc=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    def prepare(rows):
        out=[(a,c,proposals(a)) for a,c in rows]
        flat=[(a,v,f) for a,c,vs in out for v,f in vs]
        arr=[]
        with torch.inference_mode():
            for st in range(0,len(flat),16):
                b=flat[st:st+16]
                x=tok([' '.join(a) for a,v,f in b],[' '.join(v) for a,v,f in b],padding=True,truncation=True,max_length=144,return_tensors='pt')
                h=enc(**x).last_hidden_state
                mask=x.attention_mask.unsqueeze(-1)
                z=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
                arr.extend(np.c_[np.asarray([f for a,v,f in b]),z.numpy()])
        return out,np.asarray(arr)
    # Fixed rank sample: keep all available calibration/development rows.
    rank=data['rank'];rank=[rank[i] for i in rng.permutation(len(rank))[:1200]]
    F,X=prepare(rank);Y=np.asarray([a!=c and v==c for a,c,vs in F for v,f in vs])
    assert Y.any() and (~Y).any()
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    judge=make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=400,random_state=762)).fit(X,Y)
    C,CX=prepare(data['cal']);D,DX=prepare(data['dev'])
    def pred(rows,x,kind):
        p=judge.predict_proba(x)[:,1] if kind=='deberta' else x[:,0]
        out=[];at=0
        for a,c,vs in rows:out.append(p[at:at+len(vs)]);at+=len(vs)
        return out
    def score(rows,ps,t):
        tp=fp=positive=valid=vc=oracle=0
        for (a,c,vs),p in zip(rows,ps):
            positive+=a!=c;valid+=a==c;oracle+=a!=c and any(v==c for v,f in vs)
            v=vs[int(np.argmax(p))][0] if len(p) and max(p)>=t else a
            good=v==c and a!=c;tp+=good;fp+=v!=a and not good;vc+=a==c and v!=a
        return dict(tp=int(tp),fp=int(fp),precision=tp/max(1,tp+fp),recall=tp/max(1,positive),valid_false_correction=vc/max(1,valid),oracle=oracle/max(1,positive),accepted=int(tp+fp))
    def gate(d):return d['precision']>=.95 and d['recall']>=.4 and d['valid_false_correction']<=.02 and d['tp']>=20
    for kind in ('tag_only','deberta'):
        cp,dp=pred(C,CX,kind),pred(D,DX,kind)
        thresholds=np.unique(np.r_[.001,[max(p) for p in cp if len(p)],1.01])
        opts=[(float(t),score(C,cp,t)) for t in thresholds]
        good=[x for x in opts if gate(x[1])]
        t,c=max(good,key=lambda x:x[1]['recall']) if good else (1.01,score(C,cp,1.01))
        d=score(D,dp,t)
        front=[x for x in opts if x[1]['precision']>=.95 and x[1]['valid_false_correction']<=.02 and x[1]['accepted']>=10]
        best=max(front,key=lambda x:x[1]['recall']) if front else None
        emit(experiment='grammar_tag_deberta_v1',arm=kind,edit_classes=len(tag.classes_),fit_candidates=len(Y),positive_candidates=int(Y.sum()),threshold=t,cal=c,dev=d,precision95_frontier=None if best is None else dict(cal=best[1],dev=score(D,dp,best[0])),quality_gate=bool(good and gate(d)),release_eligible=False,scope='GECToR-inspired local token tagger and frozen DeBERTa pair verifier; reused CC0 synthetic split; no real learner or official GECToR training')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
