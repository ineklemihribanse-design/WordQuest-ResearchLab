"""Grammar V5: structural features vs lexical memorization on authored pairs.
No BLiMP training; no automatic corrections; parser itself can be wrong.
"""
import argparse,pathlib,collections,time
import numpy as np
from grammar_v3_robustness import PATTERNS,NOUNS,VERBS,ADJ,NEG
from voice_real_pilot import out,counts
from reliability_v5 import upper
def run():
    import spacy
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline,FeatureUnion
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import hstack
    nlp=spacy.load('en_core_web_sm',disable=['ner'])
    assert nlp.meta['license']=='MIT' and nlp.meta['version']=='3.8.0'
    source={}
    for kind,patterns in PATTERNS:
        sets={}
        for idx,s in enumerate(('fit','cal','dev')):
            ns=NOUNS[:18] if idx==0 else NOUNS[18:24] if idx==1 else NOUNS[24:]
            vs=VERBS[:6] if idx==0 else VERBS[6:8] if idx==1 else VERBS[8:]
            ads=ADJ[:2] if idx==0 else ADJ[2:4] if idx==1 else ADJ[4:]
            ps=patterns[:2] if idx<2 else patterns[2:]
            rows=[]
            for good,bad in ps:
                for n,pl in ns:
                    for base,third,past,ing in vs:
                        for adj in ads:
                            fmt=dict(n=n,plural=pl,base=base,third=third,past=past,ing=ing,adj=adj)
                            rows.extend([(good.format(**fmt),0),(bad.format(**fmt),1)])
            sets[s]=list(dict.fromkeys(rows))
        source[kind]=sets
    vocab=sorted({x for v in source.values() for rows in v.values() for x,y in rows}|{x for v in NEG.values() for x in v})
    def structure(doc):
        feats=collections.Counter()
        tags=[t.tag_ for t in doc if not t.is_space]
        pos=[t.pos_ for t in doc if not t.is_space]
        for seq,label in ((tags,'tag'),(pos,'pos')):
            for k in (1,2,3):
                for i in range(len(seq)-k+1):feats[label+':'+':'.join(seq[i:i+k])]+=1
        for t in doc:
            h=t.head
            feats['dep:'+t.dep_+':'+t.tag_+':'+h.tag_]+=1
            if t.dep_ in ('nsubj','nsubjpass'):
                feats['subject:'+str(t.morph.get('Number'))+':'+str(t.morph.get('Person'))+':'+h.tag_]+=1
                if t.lower_ in ('he','she','it','they','we','i','you'):
                    feats['person:'+t.lower_+':'+h.tag_]+=1
            if t.dep_ in ('aux','auxpass'):
                feats['aux:'+t.lemma_+':'+t.tag_+':'+h.tag_]+=1
            if t.lower_ in ('a','an','two','three','four','although','but','if','would','could','might','can','should','yesterday','ago','enjoy','enjoys','interested'):
                following=doc[t.i+1] if t.i+1<len(doc) else None
                if following is not None:feats['function:'+t.lower_+':'+following.tag_]+=1
            if t.lower_ in ('a','an') and t.i+1<len(doc):
                nxt=doc[t.i+1].lower_
                # Vowel-letter cue, not a full pronunciation rule; exceptions require gold.
                feats['article:'+t.lower_+':'+str(nxt[:1] in 'aeiou')]+=1
        return dict(feats)
    struct={x:structure(d) for x,d in zip(vocab,nlp.pipe(vocab,batch_size=64))}
    for kind,sets in source.items():
        data={};seen=set()
        for s in ('fit','cal','dev'):
            pairs=sets[s]+[(x,0) for k,v in source.items() if k!=kind for x,y in v[s] if y==0]+[(x,0) for x in NEG[s]]
            labels={}
            for x,y in pairs:
                if x in labels and labels[x]!=y:raise ValueError('conflicting label')
                labels[x]=y
            data[s]=[(x,y) for x,y in labels.items() if x.casefold() not in seen]
            seen.update(x.casefold() for x,y in data[s])
        a,b,c=[data[s] for s in ('fit','cal','dev')];xs,cs,ds=[[x for x,y in r] for r in (a,b,c)];y,cy,dy=[np.array([y for x,y in r]) for r in (a,b,c)]
        lexical=FeatureUnion([('w',TfidfVectorizer(ngram_range=(1,3))),('c',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))])
        x1=lexical.fit_transform(xs);c1=lexical.transform(cs);d1=lexical.transform(ds)
        dv=DictVectorizer();x2=dv.fit_transform([struct[x] for x in xs]);c2=dv.transform([struct[x] for x in cs]);d2=dv.transform([struct[x] for x in ds])
        for name,x,p,q in [('lexical',x1,c1,d1),('structural',x2,c2,d2),('combined',hstack([x1,x2]),hstack([c1,c2]),hstack([d1,d2]))]:
            m=LogisticRegression(C=3,class_weight='balanced',max_iter=400,random_state=762);m.fit(x,y);cp=m.predict_proba(p)[:,1];dp=m.predict_proba(q)[:,1]
            opts=[(float(t),counts(cy,cp>=t)) for t in np.r_[np.arange(.5,.991,.025),1.01]]
            ok=[(t,r) for t,r in opts if (r['precision'] or 0)>=.98 and r['tp']>=5]
            t,r=max(ok,key=lambda z:z[1]['recall']) if ok else (1.01,counts(cy,cp>=1.01))
            result=counts(dy,dp>=t);tp,fp,fn=result['tp'],result['fp'],result['fn'];den=1.25*tp+.25*fn+fp
            out(dict(experiment='grammar_v5_structure',kind=kind,model=name,fit=len(a),cal=len(b),dev=len(c),threshold=t,cal_gate=bool(ok),cal_metrics=r,dev_metrics=result,dev_f05=1.25*tp/den if den else None,dev_row_error_upper=upper(fp,tp+fp),quality_gate_pass=bool(ok and (result['precision'] or 0)>=.98 and (result['recall'] or 0)>=.8),scope='authored construction holdout, parser feature study; correlated templates; confidence bound diagnostic only; no edit span or learner gold',release_eligible=False))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':run()
