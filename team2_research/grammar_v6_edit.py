"""GECToR-inspired edit tagging pilot. Learns candidate edits ONLY on fit.
No pretrained GECToR weights or human claims. Original authored lexical/construction
holdout; no BLiMP training. Single contiguous edit only, abstain on unknowns.
"""
import collections,difflib,re
import numpy as np
from grammar_v3_robustness import PATTERNS,NOUNS,VERBS,ADJ,NEG
from voice_real_pilot import out
from reliability_v5 import upper
def words(s):return re.findall(r"\w+(?:'\w+)?|[^\w\s]",s)
def single_edit(bad,good):
    a,b=words(bad),words(good)
    ops=[(i,j,tuple(b[k:l])) for op,i,j,k,l in difflib.SequenceMatcher(a=a,b=b,autojunk=False).get_opcodes() if op!='equal']
    return ops[0] if len(ops)==1 else None
def build():
    result={s:{} for s in ('fit','cal','dev')}
    for kind,patterns in PATTERNS:
        for idx,s in enumerate(result):
            ns=NOUNS[:18] if idx==0 else NOUNS[18:24] if idx==1 else NOUNS[24:]
            vs=VERBS[:6] if idx==0 else VERBS[6:8] if idx==1 else VERBS[8:]
            ads=ADJ[:2] if idx==0 else ADJ[2:4] if idx==1 else ADJ[4:]
            for good,bad in (patterns[:2] if idx<2 else patterns[2:]):
                for n,pl in ns:
                    for base,third,past,ing in vs:
                        for adj in ads:
                            fmt=dict(n=n,plural=pl,base=base,third=third,past=past,ing=ing,adj=adj)
                            g,b=good.format(**fmt),bad.format(**fmt);e=single_edit(b,g)
                            for text,target in [(g,None),(b,e if e is not None else 'unsupported')]:
                                if text in result[s] and result[s][text]!=target:raise ValueError('conflicting correction reference')
                                result[s][text]=target
            for text in NEG[s]:result[s].setdefault(text,None)
    seen=set()
    for s,rows in result.items():
        result[s]={t:e for t,e in rows.items() if t.casefold() not in seen}
        seen.update(t.casefold() for t in result[s])
    return result
def run():
    import spacy
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    nlp=spacy.load('en_core_web_sm',disable=['ner']);assert nlp.meta['license']=='MIT'
    sets=build();rules=collections.defaultdict(set)
    for t,e in sets['fit'].items():
        if isinstance(e,tuple):
            i,j,repl=e;rules[tuple(words(t)[i:j])].add(repl)
    assert rules
    # Candidate generator: fit-learned replacements and a generic inflection
    # map from the fit lexicon only. No lookup into held-out reference edits.
    def candidates(text,doc):
        a=words(text)
        if [t.text for t in doc]!=a:return []
        result=[]
        for i in range(len(a)+1):
            for j in range(i,min(i+3,len(a))+1):
                for repl in sorted(rules.get(tuple(a[i:j]),())):
                    if tuple(a[i:j])!=repl:result.append((i,j,repl))
        return list(dict.fromkeys(result))
    def features(doc,e):
        i,j,repl=e;z={'length':j-i,'repl_length':len(repl),'old':' '.join(t.lower_ for t in doc[i:j]),'new':' '.join(repl),'left_pos':doc[i-1].tag_ if i else 'BOS','right_pos':doc[j].tag_ if j<len(doc) else 'EOS'}
        for p in range(max(0,i-2),min(len(doc),j+2)):
            t=doc[p];z['pos'+str(p-i)]=t.tag_;z['dep'+str(p-i)]=t.dep_;z['head'+str(p-i)]=t.head.tag_
            if t.lower_ in ('she','he','they','we','i','you','a','an','the','to','can','would','although','but'):z['function'+str(p-i)]=t.lower_
        return z
    rows={}
    for s,data in sets.items():
        prepared=[]
        for (text,gold),doc in zip(data.items(),nlp.pipe(data.keys(),batch_size=64)):
            cand=candidates(text,doc)
            prepared.append((gold,cand,[features(doc,e) for e in cand]))
        rows[s]=prepared
    f=[];y=[]
    for gold,cand,feat in rows['fit']:
        f.extend(feat);y.extend(int(e==gold) for e in cand)
    assert len(set(y))==2
    v=DictVectorizer();x=v.fit_transform(f);m=LogisticRegression(C=3,class_weight='balanced',max_iter=400,random_state=762);m.fit(x,y)
    def predict(rows):
        result=[]
        for gold,cand,feat in rows:
            if cand:
                p=m.predict_proba(v.transform(feat))[:,1];i=int(p.argmax());result.append((gold,cand[i],float(p[i]),gold in cand))
            else:result.append((gold,None,0.,False))
        return result
    cal,dev=map(predict,(rows['cal'],rows['dev']))
    def score(data,t):
        tp=fp=fn=neg=wrong_valid=eligible=reachable=0
        for gold,edit,conf,can in data:
            accepted=edit is not None and conf>=t
            pos=gold is not None;eligible+=int(pos);reachable+=int(pos and can)
            correct=accepted and edit==gold and pos
            tp+=int(correct);fp+=int(accepted and not correct);fn+=int(pos and not correct)
            neg+=int(not pos);wrong_valid+=int(not pos and accepted)
        return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/eligible if eligible else None,valid_false_correction=wrong_valid/neg if neg else None,candidate_oracle_recall=reachable/eligible if eligible else None,accepted_error_upper_row_assumption=upper(fp,tp+fp))
    opts=[(float(t),score(cal,t)) for t in np.r_[np.arange(.5,.991,.025),1.01]]
    ok=[(t,r) for t,r in opts if (r['precision'] or 0)>=.98 and r['tp']>=5]
    t,r=max(ok,key=lambda z:z[1]['recall']) if ok else (1.01,score(cal,1.01))
    d=score(dev,t)
    out(dict(experiment='grammar_v6_edit_tag',fit_candidate_rows=len(y),fit_positive=sum(y),records={s:len(v) for s,v in rows.items()},learned_source_spans=len(rules),threshold=t,cal_gate=bool(ok),cal=r,dev=d,quality_gate_pass=bool(ok and (d['precision'] or 0)>=.98 and (d['recall'] or 0)>=.8),scope='authored edit tags, single contiguous span; candidate coverage limits, no GECToR checkpoint, no independent learner evidence',release_eligible=False))
if __name__=='__main__':run()
