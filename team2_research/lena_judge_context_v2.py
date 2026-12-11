"""Lena Judge V2: contextual sentence-pair verifier, controlled candidate discrimination only."""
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
    from transformers import AutoTokenizer,AutoModel
    from nextgen_candidate_admission import verified
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(2);torch.manual_seed(762);rng=np.random.default_rng(762)
    repo='intfloat/multilingual-e5-small';rev='614241f622f53c4eeff9890bdc4f31cfecc418b3'
    m=api.model_info(repo,revision=rev,files_metadata=True)
    assert m.sha==rev and license_of(m)=='mit' and not m.private and not m.gated
    names=[v.rfilename for v in m.siblings if v.rfilename in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model')]
    assert 'config.json' in names and 'model.safetensors' in names
    paths={n:verified(repo,m,n,work,512*1024**2) for n in names};folder=paths['config.json'].parent
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    enc=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    # Gold is explicitly offered to measure verifier discrimination, not generator recall.
    # All candidate labels are exact-reference proxies.
    swaps={'one':'two','two':'three','three':'four','first':'second','always':'never','never':'always','before':'after','after':'before','more':'less','less':'more','he':'she','she':'he','him':'her','her':'him'}
    def mutate(c,a):
        for j,w in enumerate(c):
            z=swaps.get(w.lower())
            if z and w in a:
                z=z.capitalize() if w[0].isupper() else z
                v=c[:j]+(z,)+c[j+1:]
                if v not in (a,c):return v
        for j,w in enumerate(c):
            if w.isdigit():
                v=c[:j]+(str(int(w)+1),)+c[j+1:]
                if v not in (a,c):return v
        return None
    def pairs(rows,cap):
        positives=[(a,c) for a,c in rows if a!=c];valid=[(a,c) for a,c in rows if a==c]
        order=lambda x:[x[i] for i in rng.permutation(len(x))[:cap]]
        result=[]
        for a,c in order(positives):
            result.extend([(a,c,1,'gold'),(a,a,0,'unchanged_error')])
            d=edits(a,c)
            if len(d)>1:
                v=list(a)
                for i,j,z in reversed(d[:-1]):v[i:j]=z
                v=tuple(v)
                if v not in (a,c):result.append((a,v,0,'partial_exact_proxy'))
            v=mutate(c,a)
            if v is not None:result.append((a,v,0,'meaning_contrast'))
        for a,c in order(valid):
            v=mutate(c,a)
            if v is not None:result.append((a,v,0,'valid_meaning_contrast'))
            # Introduce a conservative surface corruption, not a semantic rewrite.
            for j,w in enumerate(a):
                if w.lower() in ('is','are','was','were','has','have','a','an'):
                    z={'is':'are','are':'is','was':'were','were':'was','has':'have','have':'has','a':'an','an':'a'}[w.lower()]
                    z=z.capitalize() if w[0].isupper() else z
                    result.append((a,a[:j]+(z,)+a[j+1:],0,'valid_surface_contrast'));break
        return result
    train=pairs(data['rules'],1000);cal=pairs(data['cal'],300);dev=pairs(data['dev'],300)
    assert len(train)>=2000 and min(len(cal),len(dev))>=400
    emit(event='lena_judge_cohorts',counts={k:dict(collections.Counter(r[3] for r in v)) for k,v in [('fit',train),('cal',cal),('dev',dev)]},revision=rev)
    def features(rows):
        result=[]
        with torch.inference_mode():
            for i in range(0,len(rows),32):
                batch=rows[i:i+32]
                # Joint encoding lets each candidate attend to the original.
                x=tok(['query: '+' '.join(a) for a,b,y,k in batch],['passage: '+' '.join(b) for a,b,y,k in batch],padding=True,truncation=True,max_length=160,return_tensors='pt')
                h=enc(**x).last_hidden_state;mask=x.attention_mask.unsqueeze(-1)
                v=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
                v=torch.nn.functional.normalize(v,dim=-1).numpy()
                surface=[]
                for a,b,y,k in batch:
                    d=edits(a,b)
                    surface.append([len(a),len(b)-len(a),len(d),sum(j-i for i,j,z in d),sum(len(z) for i,j,z in d),difflib.SequenceMatcher(None,a,b,autojunk=False).ratio(),float(a==b)])
                result.append(np.column_stack((v,np.asarray(surface))))
        return np.concatenate(result)
    A,C,D=map(features,(train,cal,dev));y=np.asarray([r[2] for r in train])
    def metric(rows,p,t):
        accepted=np.asarray(p)>=t;y=np.asarray([r[2] for r in rows],dtype=bool)
        tp=int((accepted&y).sum());fp=int((accepted&~y).sum())
        groups={}
        for k in sorted({r[3] for r in rows if not r[2]}):
            ix=np.asarray([r[3]==k for r in rows]);groups[k]=float(accepted[ix].mean())
        return dict(tp=tp,fp=fp,precision=tp/max(1,tp+fp),recall=tp/max(1,int(y.sum())),negative_accept=fp/max(1,int((~y).sum())),negative_by_family=groups)
    def gate(v):
        return v['precision']>=.95 and v['recall']>=.4 and v['negative_accept']<=.02 and v['tp']>=20
    for name,a,c,d in [('surface_only',A[:,-7:],C[:,-7:],D[:,-7:]),('contextual',A,C,D)]:
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,random_state=762)).fit(a,y)
        cp=clf.predict_proba(c)[:,1];dp=clf.predict_proba(d)[:,1]
        opts=[(float(t),metric(cal,cp,t)) for t in np.unique(np.r_[0.,cp,1.01])]
        ok=[x for x in opts if gate(x[1])]
        t,cr=max(ok,key=lambda x:x[1]['recall']) if ok else (1.01,metric(cal,cp,1.01))
        dr=metric(dev,dp,t)
        frontier=[x for x in opts if x[1]['tp']>=10 and x[1]['negative_accept']<=.02]
        f=max(frontier,key=lambda x:x[1]['recall']) if frontier else None
        emit(experiment='lena_judge_context_v2',arm=name,threshold=t,cal=cr,dev=dr,gate=bool(ok and gate(dr)),frontier=None if f is None else dict(threshold=f[0],cal=f[1],dev=metric(dev,dp,f[0])),release_eligible=False,scope='gold candidate supplied; exact-reference and controlled negative discrimination; not actual GEC coverage or independent human quality')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
