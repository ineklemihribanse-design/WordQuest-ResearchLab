"""Train GECToR-inspired edit proposal + contextual validator on licensed Lapsus.
No gold candidate injection at evaluation; no test data, no sentence logs.
Synthetic exact correction only, not an official GECToR checkpoint or human gold.
"""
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
    # Learn edit proposals and clean n-grams exclusively from rule-fit cohort.
    rules=collections.defaultdict(collections.Counter);context=collections.defaultdict(collections.Counter);insert=collections.Counter();uni=collections.Counter();bi=collections.Counter();tri=collections.Counter()
    for a,c in data['rules']:
        z=('<s>','<s>')+c+('</s>',);uni.update(z);bi.update(zip(z,z[1:]));tri.update(zip(z,z[1:],z[2:]))
        for i,j,r in edits(a,c):
            if j-i>3 or len(r)>3:continue
            rules[a[i:j]][r]+=1
            left=a[i-1] if i else '<s>';right=a[j] if j<len(a) else '</s>'
            for key in ((left,a[i:j],right),(left,a[i:j],None),(None,a[i:j],right)):
                context[key][r]+=1
            if i==j and len(r)==1:insert[r]+=1
    total=sum(uni.values());vocab=len(uni)
    def lm(a):
        z=('<s>','<s>')+a+('</s>',)
        score=0.
        for x,y,w in zip(z,z[1:],z[2:]):
            p=.6*(tri[x,y,w]+.2)/(bi[x,y]+.2*vocab)+.3*(bi[y,w]+.2)/(uni[y]+.2*vocab)+.1*(uni[w]+.2)/(total+.2*vocab)
            score+=math.log(p)
        return score/len(z)
    insert_top=[r for r,_ in insert.most_common(5)]
    # Context-independent morphology/closed-class proposals are a research
    # candidate expansion, never automatically accepted as corrections.
    closed=[("a","an","the"),("is","are","was","were","be","been"),("has","have","had"),("do","does","did"),("in","on","at","to","for","of","from","with"),("i","me","my","he","him","his","she","her","they","them","their","we","us","our"),("this","these","that","those")]
    conf={w:tuple(z for z in row if z!=w) for row in closed for w in row}
    def variants(w):
        v=set(conf.get(w,()))
        if w.isalpha() and len(w)>=3:
            v.update((w+"s",w+"ed",w+"ing"))
            if w.endswith("s") and len(w)>3:v.add(w[:-1])
            if w.endswith("es") and len(w)>4:v.add(w[:-2])
            if w.endswith("ies") and len(w)>4:v.add(w[:-3]+"y")
            if w.endswith("y"):v.add(w[:-1]+"ies")
            if w.endswith("ed") and len(w)>4:v.update((w[:-2],w[:-1]))
            if w.endswith("ing") and len(w)>5:v.update((w[:-3],w[:-3]+"e"))
            if w.endswith("e"):v.update((w+"d",w[:-1]+"ing"))
        return sorted(z for z in v if z in uni and z!=w)
    mode="baseline"
    def candidates(a):
        base=lm(a)
        def single(z):
            out={}
            for i in range(len(z)+1):
                for j in range(i,min(len(z),i+3)+1):
                    span=z[i:j];left=z[i-1] if i else '<s>';right=z[j] if j<len(z) else '</s>'
                    c=collections.Counter(dict(rules.get(span,collections.Counter()).most_common(5)))
                    ctx=collections.Counter()
                    for key in ((left,span,right),(left,span,None),(None,span,right)):
                        ctx.update(context.get(key,collections.Counter()))
                    c.update(dict(ctx.most_common(6)))
                    for r,n in c.most_common(8):
                        if i==j and r not in insert_top and not ctx[r]:continue
                        v=z[:i]+r+z[j:]
                        if v!=z and v:
                            meta=(i,j-i,len(r),n,ctx[r])
                            if v not in out or meta[-1]>out[v][-1]:out[v]=meta
                if mode!="baseline" and i<len(z):
                    # Drop one word, replace with a licensed clean-corpus
                    # supported inflection or closed-class confusable.
                    if len(z)>1:out.setdefault(z[:i]+z[i+1:],(i,1,0,0,0))
                    for v in variants(z[i]):
                        out.setdefault(z[:i]+(v,)+z[i+1:],(i,1,1,0,0))
                if mode!="baseline":
                    for v in ("a","an","the","to","of","is","are","in","on","at","for","and"):
                        if v in uni:out.setdefault(z[:i]+(v,)+z[i:], (i,0,1,0,0))
                if i+1<len(z):
                    v=z[:i]+(z[i+1],z[i])+z[i+2:]
                    if v!=z:out.setdefault(v,(i,2,2,0,0))
            return out
        # Bounded two-edit beam; no access to target sentence.
        first=single(a);scores={a:base}
        def cached(z):
            if z not in scores:scores[z]=lm(z)
            return scores[z]
        ranked=sorted(first,key=lambda z:(cached(z)-base+.03*math.log1p(first[z][-1]),z),reverse=True)
        allrows={a:(0,0,0,0,0,0)}
        for z in ranked[:64 if mode=='baseline' else 120]:allrows[z]=(*first[z],1)
        for z in ranked[:6 if mode=='baseline' else 12]:
            meta=first[z];second=single(z)
            for v in sorted(second,key=lambda v:(cached(v)+.03*math.log1p(second[v][-1]),v),reverse=True)[:8 if mode=='baseline' else 12]:
                if v==a:continue
                q=second[v];allrows.setdefault(v,(meta[0],meta[1]+q[1],meta[2]+q[2],meta[3]+q[3],meta[4]+q[4],2))
        rows=[]
        for z,(i,old,new,n,ctx,depth) in allrows.items():
            q=cached(z);feat=[base,q,q-base,float(z==a),i/max(1,len(a)),old,new,math.log1p(n),len(a),len(z)-len(a),math.log1p(ctx),depth]
            rows.append((z,feat))
        return rows
    # Keep acceptance training separate from ranker training, grouped by
    # original clean sentence (already deduplicated at intake).
    def hashkey(c):return int(hashlib.sha256(("accept:"+" ".join(c)).encode()).hexdigest()[:8],16)
    rank_fit=[(a,c) for a,c in data["rank"] if hashkey(c)%3!=0]
    accept_fit=[(a,c) for a,c in data["rank"] if hashkey(c)%3==0]
    assert len(rank_fit)>500 and len(accept_fit)>200
    assert not {c for a,c in rank_fit}&{c for a,c in accept_fit}
    detect=make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(2,5),min_df=2,max_features=70000,sublinear_tf=True),LogisticRegression(C=4,max_iter=300,class_weight="balanced",random_state=762))
    detect.fit([" ".join(a) for a,c in data["rules"]],[a!=c for a,c in data["rules"]])
    def det(rows):return detect.predict_proba([" ".join(a) for a,c in rows])[:,1]
    da,dc,dd=map(det,(accept_fit,data["cal"],data["dev"]))
    def score(rows,p,t):
        tp=fp=fn=valid=valid_changed=oracle=positive=0
        for (a,c,z,features,reach),q in zip(rows,p):
            accepted=z!=a and q>=t;pos=a!=c;correct=accepted and z==c and pos
            tp+=correct;fp+=accepted and not correct;fn+=pos and not correct;positive+=pos;oracle+=pos and reach;valid+=not pos;valid_changed+=accepted and not pos
        return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=tp/max(1,tp+fp),recall=tp/max(1,positive),valid_false_correction=valid_changed/max(1,valid),candidate_oracle_recall=oracle/max(1,positive),accepted=int(tp+fp))
    def evaluate(name,cal,dev,cs,ds):
        thresholds=np.unique(np.r_[0.,1.01,cs,np.quantile(cs,np.linspace(0,1,101))])
        opts=[(float(t),score(cal,cs,t)) for t in thresholds]
        def gate(r):return r["precision"]>=.95 and r["recall"]>=.4 and r["valid_false_correction"]<=.02 and r["tp"]>=20
        ok=[(t,r) for t,r in opts if gate(r)]
        t,cr=max(ok,key=lambda z:z[1]["recall"]) if ok else (1.01,score(cal,cs,1.01));dr=score(dev,ds,t)
        front=[(t,r) for t,r in opts if r["valid_false_correction"]<=.02 and r["accepted"]>=10]
        b=max(front,key=lambda z:(z[1]["recall"],z[1]["precision"])) if front else None
        emit(experiment="v9_grammar_"+name,threshold=t,cal=cr,dev=dr,quality_gate_pass=bool(ok and gate(dr)),frontier=None if b is None else dict(threshold=b[0],cal=b[1],dev=score(dev,ds,b[0])),dev_at_zero=score(dev,ds,0.),release_eligible=False,scope="exact normalized synthetic correction, separate rank and accept fit; no human gold")
    for mode in ("baseline","expanded"):
        x=[];y=[]
        for a,c in rank_fit:
            for z,f in candidates(a):
                if z!=a:x.append(f);y.append(z==c)
        y=np.asarray(y);assert y.sum()>=50 and (~y).any()
        model=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,l2_regularization=2,random_state=762).fit(np.asarray(x),y,sample_weight=np.where(y,max(1.,(~y).sum()/y.sum()),1.))
        del x,y
        def pred(rows,detection):
            out=[]
            for (a,c),detp in zip(rows,detection):
                cand=[(z,f) for z,f in candidates(a) if z!=a]
                if not cand:
                    out.append((a,c,a,[0.]*17,False));continue
                p=model.predict_proba(np.asarray([f for z,f in cand]))[:,1];order=np.argsort(-p,kind="stable");ix=int(order[0]);second=float(p[order[1]]) if len(p)>1 else 0.
                z,f=cand[ix]
                features=[float(p[ix]),second,float(p[ix]-second),float(detp),float(len(cand))]+f
                assert len(features)==17
                out.append((a,c,z,features,any(v==c for v,_ in cand)))
            return out
        af=pred(accept_fit,da);cal=pred(data["cal"],dc);dev=pred(data["dev"],dd)
        F,C,D=[np.asarray([r[3] for r in rows]) for rows in (af,cal,dev)]
        y=np.asarray([a!=c and z==c for a,c,z,_,_ in af])
        assert y.sum()>=10 and (~y).any()
        emit(event="V9_GRAMMAR_BANK",mode=mode,rank_fit=len(rank_fit),accept_fit=len(af),accept_true=int(y.sum()),cal=len(cal),dev=len(dev),candidate_oracle_cal=score(cal,C[:,0],2.)["candidate_oracle_recall"],candidate_oracle_dev=score(dev,D[:,0],2.)["candidate_oracle_recall"])
        evaluate(mode+"_rank",cal,dev,C[:,0],D[:,0])
        evaluate(mode+"_rank_detector_product",cal,dev,C[:,0]*C[:,3],D[:,0]*D[:,3])
        for name,m in [("lr",make_pipeline(__import__("sklearn.preprocessing",fromlist=["StandardScaler"]).StandardScaler(),LogisticRegression(C=.5,max_iter=300,random_state=762))),("hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=8,random_state=762))]:
            m.fit(F,y)
            evaluate(mode+"_accept_"+name,cal,dev,m.predict_proba(C)[:,1],m.predict_proba(D)[:,1])
    emit(status="V9_GRAMMAR_TERMINAL",comparisons=8,release_eligible=False)
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as w:run(w)
