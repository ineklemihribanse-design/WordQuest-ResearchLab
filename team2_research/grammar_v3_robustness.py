"""Grammar robustness evaluation: original authored minimal pairs with disjoint
lexical and construction families; no human gold or automatic correction activation.
"""
import argparse,pathlib,time,collections,hashlib
import numpy as np
from voice_real_pilot import out,counts
from sklearn.pipeline import make_pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
PATTERNS=[
('agreement',[('They {base} the {n}.','They {third} the {n}.'),('She {third} the {n}.','She {base} the {n}.'),('Every morning he {third} the {n}.','Every morning he {base} the {n}.')]),
('tense',[('Yesterday I {past} the {n}.','Yesterday I will {base} the {n}.'),('Last week they {past} the {n}.','Last week they will {base} the {n}.'),('Two days ago we {past} the {n}.','Two days ago we will {base} the {n}.')]),
('article',[('I bought an {adj} {n}.','I bought a {adj} {n}.'),('She saw an {adj} {n}.','She saw a {adj} {n}.'),('There is an {adj} {n}.','There is a {adj} {n}.')]),
('preposition',[('I am interested in the {n}.','I am interested on the {n}.'),('She is interested in the {n}.','She is interested at the {n}.'),('They are interested in the {n}.','They are interested to the {n}.')]),
('plural',[('I bought two {plural}.','I bought two {n}.'),('There are three {plural}.','There are three {n}.'),('We need four {plural}.','We need four {n}.')]),
('pronoun',[('She gave him the {n}.','She gave he the {n}.'),('I showed her the {n}.','I showed she the {n}.'),('They sent us the {n}.','They sent we the {n}.')]),
('auxiliary',[('Does she need the {n}?','Do she need the {n}?'),('Do they want the {n}?','Does they want the {n}?'),('Does he know the {n}?','Do he know the {n}?')]),
('modal',[('She can {base} the {n}.','She can {third} the {n}.'),('He might {base} the {n}.','He might {third} the {n}.'),('They should {base} the {n}.','They should {third} the {n}.')]),
('order',[('Where is the {n}?','Where the {n} is?'),('What is the {n}?','What the {n} is?'),('Where was the {n}?','Where the {n} was?')]),
('conditional',[('If I had time, I would {base} the {n}.','If I had time, I would to {base} the {n}.'),('If she had time, she could {base} the {n}.','If she had time, she could to {base} the {n}.'),('If we had time, we might {base} the {n}.','If we had time, we might to {base} the {n}.')]),
('conjunction',[('Although it rained, I {past} the {n}.','Although it rained, but I {past} the {n}.'),('Although it was cold, we {past} the {n}.','Although it was cold, but we {past} the {n}.'),('Although it was late, they {past} the {n}.','Although it was late, but they {past} the {n}.')]),
('verb_form',[('I enjoy {ing} the {n}.','I enjoy {base} the {n}.'),('She enjoys {ing} the {n}.','She enjoys {base} the {n}.'),('They enjoy {ing} the {n}.','They enjoy {base} the {n}.')])]
NOUNS=[('book','books'),('chair','chairs'),('table','tables'),('window','windows'),('door','doors'),('box','boxes'),('bag','bags'),('cup','cups'),('bottle','bottles'),('key','keys'),('lamp','lamps'),('desk','desks'),('clock','clocks'),('picture','pictures'),('phone','phones'),('car','cars'),('bike','bikes'),('toy','toys'),('pen','pens'),('pencil','pencils'),('notebook','notebooks'),('ticket','tickets'),('map','maps'),('card','cards'),('plate','plates'),('bowl','bowls'),('spoon','spoons'),('mirror','mirrors'),('shirt','shirts'),('coat','coats')]
VERBS=[('see','sees','saw','seeing'),('find','finds','found','finding'),('buy','buys','bought','buying'),('choose','chooses','chose','choosing'),('move','moves','moved','moving'),('hold','holds','held','holding'),('open','opens','opened','opening'),('carry','carries','carried','carrying'),('take','takes','took','taking'),('look at','looks at','looked at','looking at')]
ADJ=['old','empty','excellent','unusual','interesting','expensive']
NEG={
'fit':['Um, let me think.','Could you say that again?','I have not decided yet.','I saw the book yesterday.','She reads every day.'],
'cal':['Hmm, I need a moment.','Could you explain more?','I am still thinking.','I have got a question.','I visited the museum last week.'],
'dev':['Well, maybe later.','What was the question?','I cannot remember the word.','I have a question.','Did you see the film yesterday?','The team are playing well.','The team is playing well.','I am at the weekend market.','I am on the weekend shift.','If you need me, I will be here.','I enjoy reading.','He can go.','I saw an old house.','Would you mind waiting?','She read the book.','I am gonna try.','I, uh, I went home.','Me? Not today.']}
def run():
    data={}
    for name,patterns in PATTERNS:
        sets={}
        for idx,split in enumerate(('fit','cal','dev')):
            ns=NOUNS[:18] if idx==0 else NOUNS[18:24] if idx==1 else NOUNS[24:]
            vs=VERBS[:6] if idx==0 else VERBS[6:8] if idx==1 else VERBS[8:]
            ads=ADJ[:2] if idx==0 else ADJ[2:4] if idx==1 else ADJ[4:]
            # Hold out entire surface construction in dev. Fit/cal share two
            # constructions but never the same nouns or verbs.
            ps=patterns[:2] if idx<2 else patterns[2:]
            rows=[]
            for good,bad in ps:
                for n,pl in ns:
                    for base,third,past,ing in vs:
                        for adj in ads:
                            fmt=dict(n=n,plural=pl,base=base,third=third,past=past,ing=ing,adj=adj)
                            rows.extend([(good.format(**fmt),0),(bad.format(**fmt),1)])
            sets[split]=list(dict.fromkeys(rows))
        data[name]=sets
    for name,sets in data.items():
        allsets={}
        for split in ('fit','cal','dev'):
            rows=sets[split]+[(x,0) for k,v in data.items() if k!=name for x,y in v[split] if y==0]+[(x,0) for x in NEG[split]]
            labels={}
            for x,y in rows:
                if x in labels and labels[x]!=y:raise ValueError('contradictory label')
                labels[x]=y
            allsets[split]=list(labels.items())
        # Drop any exact shared text conservatively from later splits.
        seen=set()
        for split in ('fit','cal','dev'):
            allsets[split]=[(x,y) for x,y in allsets[split] if x.casefold() not in seen]
            seen.update(x.casefold() for x,y in allsets[split])
        a,b,c=[allsets[s] for s in ('fit','cal','dev')]
        model=make_pipeline(FeatureUnion([('w',TfidfVectorizer(ngram_range=(1,3))),('c',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))]),LogisticRegression(C=10,class_weight='balanced',max_iter=300,random_state=762))
        t0=time.monotonic();model.fit([x for x,y in a],[y for x,y in a]);elapsed=time.monotonic()-t0
        cp=model.predict_proba([x for x,y in b])[:,1];dp=model.predict_proba([x for x,y in c])[:,1]
        opts=[(float(t),counts([y for x,y in b],cp>=t)) for t in np.r_[np.arange(.5,.991,.025),1.01]]
        ok=[(t,r) for t,r in opts if (r['precision'] or 0)>=.98 and r['tp']>=5]
        t,r=max(ok or opts,key=lambda z:z[1]['f1'] or 0)
        result=counts([y for x,y in c],dp>=t);tp,fp,fn=result['tp'],result['fp'],result['fn']
        f05=1.25*tp/(1.25*tp+.25*fn+fp) if tp+fp+fn else None
        out(dict(experiment='grammar_v3_robustness',kind=name,fit=len(a),cal=len(b),dev=len(c),threshold=t,cal_gate=bool(ok),cal_metrics=r,dev_metrics=result,dev_f05=f05,training_s=elapsed,scope='authored minimal pairs and hard negatives; held-out construction and lexemes; not real student gold'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':run()
