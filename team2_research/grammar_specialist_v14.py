"""V14 fast edit specialists learned only from CC0 training pairs; no neural generator retraining."""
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
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    # Single local edits with up to 2 changed tokens, learned from training only.
    # For each edit family, retain empirical context support and clean-text
    # exposure, then fit a verifier on actual generated candidates.
    from collections import Counter,defaultdict
    rules=defaultdict(Counter);positive=Counter();clean=Counter()
    articles={'a','an','the'};preps={'in','on','at','to','of','for','with','from','by','about','into','over','under'}
    protected={'not','never','no','before','after','always','left','right'}
    def anchors(v):return tuple(w.lower() for w in v if w.lower() in protected or re.fullmatch(r'\d+(?:[.,]\d+)?',w))
    def family(old,new):
        z={w.lower() for w in old+new}
        if z and z<=articles:return 'article'
        if z and z<=preps:return 'preposition'
        if len(old)==len(new)==1 and (old[0].lower().rstrip('s')==new[0].lower().rstrip('s') or old[0].lower().rstrip('ed')==new[0].lower().rstrip('ed')):return 'inflection'
        return 'other'
    def ctx(v,i,j):
        return ((v[i-1] if i else '<BOS>').lower(),(v[j] if j<len(v) else '<EOS>').lower())
    def spans(v):
        for i in range(len(v)+1):
            for n in range(0,min(2,len(v)-i)+1):
                yield i,i+n,tuple(w.lower() for w in v[i:i+n])
    for a,c in data['rules']:
        e=edits(a,c)
        if len(e)!=1:continue
        i,j,z=e[0];old=a[i:j];new=tuple(z)
        if len(old)>2 or len(new)>2 or anchors(a)!=anchors(c):continue
        low=tuple(w.lower() for w in old);dst=tuple(w.lower() for w in new)
        if low==dst:continue
        rules[low][dst]+=1
        positive[low,dst,ctx(a,i,j)]+=1
    rules={k:[(z,n) for z,n in v.most_common(8) if n>=2] for k,v in rules.items()}
    rules={k:v for k,v in rules.items() if v}
    for a,c in data['rules']:
        for i,j,k in spans(c):
            if k in rules:clean[k,ctx(c,i,j)]+=1
    def candidates(a):
        out={}
        for i,j,old in spans(a):
            if old not in rules:continue
            context=ctx(a,i,j);exposure=clean[old,context]
            for dst,n in rules[old]:
                local=positive[old,dst,context]
                if not local and n<5:continue
                new=dst
                if i<len(a) and a[i][:1].isupper() and new:new=(new[0].capitalize(),)+new[1:]
                v=a[:i]+new+a[j:]
                if not v or v==a or anchors(a)!=anchors(v):continue
                f=family(old,dst)
                x=[math.log1p(n),math.log1p(local),math.log1p(exposure),(local+1)/(exposure+local+2),len(old),len(dst),len(a),i/max(1,len(a)),float(i==0),float(j==len(a)),float(f=='article'),float(f=='preposition'),float(f=='inflection')]
                if v not in out or x[3]>out[v][0][3]:out[v]=(x,f)
        # Fixed bounded ranking, no reference label.
        return sorted(out.items(),key=lambda z:(z[1][0][3],z[1][0][1],z[1][0][0]),reverse=True)[:32]
    sets={k:[(a,c,candidates(a)) for a,c in data[k]] for k in ('rank','cal','dev')}
    X=[];Y=[]
    for a,c,vs in sets['rank']:
        for v,(x,f) in vs:X.append(x);Y.append(v==c and a!=c)
    assert len(set(Y))==2
    def evaluate(rows,p,t,margin):
        tp=fp=fn=valid=vc=oracle=pos=0;families=Counter()
        for (a,c,vs),probs in zip(rows,p):
            reach=any(v==c for v,_ in vs);oracle+=a!=c and reach;pos+=a!=c;valid+=a==c
            rank=np.argsort(probs)[::-1];v=a;fam=None
            if len(rank) and probs[rank[0]]>=t and (len(rank)==1 or probs[rank[0]]-probs[rank[1]]>=margin):
                v=vs[rank[0]][0];fam=vs[rank[0]][1][1]
            good=v==c and a!=c;changed=v!=a
            tp+=good;fp+=changed and not good;fn+=a!=c and not good;vc+=changed and a==c
            if fam:families[fam+(':correct' if good else ':wrong')]+=1
        return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=tp/max(1,tp+fp),recall=tp/max(1,pos),valid_false_correction=vc/max(1,valid),candidate_oracle_recall=oracle/max(1,pos),accepted=int(tp+fp),by_family=dict(families))
    def gate(v):return v['precision']>=.95 and v['recall']>=.4 and v['valid_false_correction']<=.02 and v['tp']>=20
    for name,model in [('lr',LogisticRegression(max_iter=500,random_state=762)),('hgb',HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,random_state=762))]:
        model.fit(X,Y)
        def pred(rows):return [model.predict_proba([x for _,(x,_) in vs])[:,1] if vs else np.zeros(0) for a,c,vs in rows]
        cp=pred(sets['cal']);dp=pred(sets['dev'])
        opts=[(t,m,evaluate(sets['cal'],cp,t,m)) for t in (.3,.4,.5,.6,.7,.8,.85,.9,.93,.95,.97,.98,.99,1.01) for m in (0.,.05,.1,.2)]
        feasible=[o for o in opts if gate(o[2])]
        front=[o for o in opts if o[2]['valid_false_correction']<=.02 and o[2]['accepted']>=10]
        strict=[o for o in front if o[2]['precision']>=.95]
        def desc(o):
            if o is None:return None
            t,m,v=o;return dict(threshold=t,margin=m,cal=v,dev=evaluate(sets['dev'],dp,t,m))
        chosen=max(feasible,key=lambda o:o[2]['recall']) if feasible else (1.01,0.,evaluate(sets['cal'],cp,1.01,0.))
        d=desc(chosen)
        emit(experiment='grammar_specialist_v14',model=name,learned_rules=len(rules),rank_candidates=len(Y),positive_candidates=int(sum(Y)),selected=d,frontier=desc(max(front,key=lambda o:o[2]['recall']) if front else None),precision95_frontier=desc(max(strict,key=lambda o:o[2]['recall']) if strict else None),quality_gate=bool(feasible and gate(d['dev'])),release_eligible=False,scope='learned local single-edit specialists; same synthetic corpus and split, no human learner acceptance; complementary to neural generation, not general grammar correction')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
