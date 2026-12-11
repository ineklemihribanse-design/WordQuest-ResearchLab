"""GECToR-inspired local edit tag candidate + independently fitted sentence verifier. Synthetic Lapsus only; no external checkpoint or learner data."""
import collections,difflib,hashlib,json,math,pathlib,re,tempfile
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from v7_source_intake import checked,license_of
from v7_grammar_lapsus import norm
def emit(**r):
    def scalar(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    print(json.dumps(r,allow_nan=False,default=scalar),flush=True)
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
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import SGDClassifier,LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    # Only local one-token edits and short insertions. Unsupported edits stay KEEP.
    def tags(a,c):
        out={}
        for i,j,z in edits(a,c):
            if j-i==1 and len(z)<=2:out[i]=('R',tuple(z))
            elif i==j and 0<len(z)<=2:out[i]=('I',tuple(z))
        return out
    keep=('K',())
    counts=collections.Counter(tag for a,c in data['rules'] for tag in tags(a,c).values())
    inventory=[keep]+[t for t,n in counts.most_common(127) if n>=5]
    index={t:i for i,t in enumerate(inventory)}
    assert len(inventory)>10
    def features(a,i):
        w=lambda j:a[j].lower() if 0<=j<len(a) else ('<END>' if j>=len(a) else '<START>')
        t=w(i);prev=w(i-1);nxt=w(i+1)
        return {'t':t,'prev':prev,'next':nxt,'p+t':prev+' '+t,'t+n':t+' '+nxt,'p+n':prev+' '+nxt,'suffix2':t[-2:],'suffix3':t[-3:],'prefix2':t[:2],'previous2':w(i-2),'next2':w(i+2),'is_digit':float(t.isdigit()),'length':min(len(t),20)}
    rng=np.random.default_rng(762);X=[];y=[]
    for a,c in data['rules']:
        gold=tags(a,c)
        for i in range(len(a)+1):
            tag=gold.get(i,keep)
            if tag not in index:continue
            if tag==keep and rng.random()>.18:continue
            X.append(features(a,i));y.append(index[tag])
    vec=DictVectorizer();Z=vec.fit_transform(X)
    assert len(set(y))==len(inventory)
    model=SGDClassifier(loss='log_loss',alpha=.0001,max_iter=40,tol=1e-4,random_state=762,average=True).fit(Z,y)
    emit(event='grammar_tag_fit',tag_classes=len(inventory),fit_positions=len(y),fit_sentences=len(data['rules']),rank_fit=len(data['rank']),cal=len(data['cal']),dev=len(data['dev']))
    def propose(rows):
        result=[]
        for a,c in rows:
            p=model.predict_proba(vec.transform([features(a,i) for i in range(len(a)+1)]))
            edits_found=[]
            for i,row in enumerate(p):
                k=1+int(np.argmax(row[1:]));kind,z=inventory[k]
                if kind=='R' and i==len(a):continue
                score=float(row[k]);margin=float(row[k]-row[0])
                if score<.08:continue
                edits_found.append((score,margin,i,kind,z))
            # Build at most three distinct candidates (top one, two, three edits).
            edits_found=sorted(edits_found,reverse=True,key=lambda t:(t[0],t[1]))[:3]
            candidates=[]
            for n in range(1,len(edits_found)+1):
                chosen=edits_found[:n];v=list(a)
                for score,margin,i,kind,z in sorted(chosen,key=lambda t:t[2],reverse=True):
                    v[i:i+(kind=='R')]=z
                v=tuple(v)
                if v==a or not v or any(z[0]==v for z in candidates):continue
                probs=[z[0] for z in chosen];margins=[z[1] for z in chosen]
                f=[len(a),len(v)-len(a),n,min(probs),max(probs),float(np.mean(probs)),min(margins),float(np.mean(margins)),sum(z[3]=='I' for z in chosen),difflib.SequenceMatcher(None,a,v,autojunk=False).ratio()]
                candidates.append((v,f))
            result.append((a,c,candidates))
        return result
    rank,cal,dev=map(propose,(data['rank'],data['cal'],data['dev']))
    X=[];y=[]
    for a,c,cs in rank:
        for z,f in cs:X.append(f);y.append(a!=c and z==c)
    assert any(y) and not all(y)
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=300,random_state=762)).fit(X,y)
    def scores(rows):
        out=[]
        for a,c,cs in rows:
            if not cs:out.append((a,c,a,0.,False));continue
            p=clf.predict_proba([f for z,f in cs])[:,1];i=int(np.argmax(p))
            out.append((a,c,cs[i][0],float(p[i]),any(z==c for z,f in cs)))
        return out
    def metric(rows,t):
        tp=fp=pos=valid=vc=oracle=0
        for a,c,z,p,reach in rows:
            changed=z!=a and p>=t;good=changed and a!=c and z==c
            tp+=good;fp+=changed and not good;pos+=a!=c;valid+=a==c;vc+=changed and a==c;oracle+=a!=c and reach
        return dict(tp=tp,fp=fp,precision=tp/max(1,tp+fp),recall=tp/max(1,pos),valid_false_correction=vc/max(1,valid),oracle_recall=oracle/max(1,pos),accepted=tp+fp)
    def gate(v):return v['precision']>=.95 and v['recall']>=.4 and v['valid_false_correction']<=.02 and v['tp']>=20
    c,d=scores(cal),scores(dev)
    opts=[(float(t),metric(c,t)) for t in np.unique([0.,1.01]+[z[3] for z in c])]
    ok=[z for z in opts if gate(z[1])]
    t,m=max(ok,key=lambda x:x[1]['recall']) if ok else (1.01,metric(c,1.01))
    front=[z for z in opts if z[1]['valid_false_correction']<=.02 and z[1]['accepted']>=10]
    b=max(front,key=lambda x:(x[1]['recall'],x[1]['precision'])) if front else None
    emit(experiment='grammar_local_edit_independent_verifier',threshold=t,cal=m,dev=metric(d,t),frontier=None if b is None else dict(threshold=b[0],cal=b[1],dev=metric(d,b[0])),quality_gate=bool(ok and gate(metric(d,t))),release_eligible=False,scope='GECToR-inspired bounded local edits, independent candidate acceptance fit; not official GECToR model; synthetic Lapsus exact match; reused dev not final independent test')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
