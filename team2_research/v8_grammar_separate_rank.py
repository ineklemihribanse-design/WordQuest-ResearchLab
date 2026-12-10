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
        for z in ranked[:64]:allrows[z]=(*first[z],1)
        for z in ranked[:6]:
            meta=first[z];second=single(z)
            for v in sorted(second,key=lambda v:(cached(v)+.03*math.log1p(second[v][-1]),v),reverse=True)[:8]:
                if v==a:continue
                q=second[v];allrows.setdefault(v,(meta[0],meta[1]+q[1],meta[2]+q[2],meta[3]+q[3],meta[4]+q[4],2))
        rows=[]
        for z,(i,old,new,n,ctx,depth) in allrows.items():
            q=cached(z);feat=[base,q,q-base,float(z==a),i/max(1,len(a)),old,new,math.log1p(n),len(a),len(z)-len(a),math.log1p(ctx),depth]
            rows.append((z,feat))
        return rows
    x=[];y=[]
    # Train proposal ranking only on non-original candidates, separating the
    # decision to edit from the decision which replacement to choose.
    for a,c in data['rank']:
        for z,f in candidates(a):
            if z==a:continue
            x.append(f);y.append(int(z==c))
    assert sum(y)>=100 and len(set(y))==2
    y=np.asarray(y);model=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,l2_regularization=2,random_state=762)
    model.fit(np.asarray(x),y,sample_weight=np.where(y==1,max(1,(len(y)-sum(y))/sum(y)),1))
    emit(event='edit_rank_fit',revision=rev,records={k:len(v) for k,v in data.items()},candidate_rows=len(y),correct_candidates=int(sum(y)),learned_edit_spans=len(rules))
    def predictions(k):
        out=[]
        for a,c in data[k]:
            cand=[(z,f) for z,f in candidates(a) if z!=a]
            if not cand:
                out.append((a,c,a,-1.,False));continue
            p=model.predict_proba(np.asarray([f for _,f in cand]))[:,1]
            ix=int(np.argmax(p));z=cand[ix][0]
            # The separately calibrated candidate score no longer subtracts
            # an incomparable probability assigned to the unchanged sentence.
            confidence=float(p[ix])
            out.append((a,c,z,confidence,any(v==c for v,_ in cand)))
        return out
    def score(rows,t):
        tp=fp=fn=valid=valid_changed=oracle=positive=0
        for a,c,z,p,reach in rows:
            accepted=z!=a and p>=t;pos=a!=c;correct=accepted and z==c and pos
            tp+=correct;fp+=accepted and not correct;fn+=pos and not correct;positive+=pos;oracle+=pos and reach;valid+=not pos;valid_changed+=accepted and not pos
        return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,positive),valid_false_correction=valid_changed/max(1,valid),candidate_oracle_recall=oracle/max(1,positive),accepted=tp+fp)
    cal=predictions('cal');dev=predictions('dev')
    opts=[(float(t),score(cal,t)) for t in np.arange(0,1,.01)]
    ok=[(t,r) for t,r in opts if r['precision']>=.95 and r['recall']>=.4 and r['valid_false_correction']<=.02 and r['tp']>=20]
    t,cr=max(ok,key=lambda v:v[1]['recall']) if ok else (1.01,score(cal,1.01));dr=score(dev,t)
    emit(experiment='v8_grammar_separate_rank',threshold=t,cal=cr,dev=dr,dev_at_zero=score(dev,0),quality_gate_pass=bool(ok and dr['precision']>=.95 and dr['recall']>=.4 and dr['valid_false_correction']<=.02),scope='separate non-original candidate rank and calibrated edit acceptance; exact normalized synthetic correction; no human gold or deployment',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
