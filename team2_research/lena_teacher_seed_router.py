"""WordQuest authored teacher seed corpus and fast deterministic intent routing.
Synthetic text only; no user data, no LLM-generated ground truth. Disjoint phrasing families.
"""
import collections,hashlib,json,re,time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion,make_pipeline
from sklearn.linear_model import LogisticRegression
LEVELS=('A1','A2','B1','B2','C1','C2','YDS')
# Authored response families: each provides a useful action, not a speculative grade.
INTENTS={
'repeat':(['say that again','repeat the sentence','can you repeat it','please say it once more','let me hear that again','repeat what you said'],['could you run that by me again','one more time please','I need to hear it once again'],['say it again please','could I hear your last sentence again','please repeat your explanation'],['Of course. I can repeat the last sentence.','Certainly. Let us go through the last sentence again.']),
'slow':(['speak slowly','slow down please','talk more slowly','that was too fast','please reduce your speed','can you speak slower'],['I cannot keep up with your pace','could you lower your speaking speed','please take more time with each word'],['not so quickly please','can you say things at a slower pace','I need you to speak a little slower'],['Sure. I will speak more slowly.','Certainly. I will use a slower pace and clearer pauses.']),
'hint':(['give me a hint','a clue please','help me find the answer','can I have a hint','do not give the answer yet','a small clue please'],['point me in the right direction','help without revealing the solution','could you offer a little guidance'],['I need a clue not the solution','give me a nudge toward the answer','can you hint at the next step'],['Let us look at the first part together.','We can start by identifying the clue in the question.']),
'continue':(['next question','let us continue','keep going','give me another exercise','move on please','I am ready for the next one'],['shall we go to the next activity','I want to carry on practising','another task would be nice'],['let us go on to the next example','can we move forward now','I am ready to try again'],['Great. Let us try another question.','Excellent. We can continue with another example.']),
'meaning':(['what does this word mean','explain the meaning','define this word','tell me the definition','what is the meaning','help me understand this term'],['what is meant by this expression','could you clarify the meaning of the term','I need a definition'],['how should I understand this word','what does that expression signify','can you explain this vocabulary item'],['Which word would you like me to explain?','Which expression should we examine in context?']),
'example':(['give me an example','use it in a sentence','show me an example sentence','can you give an example','provide an example please','show how to use it'],['illustrate it with a sentence','could you demonstrate its usage','let me see it in context'],['show me how the word fits in a sentence','can I have an illustration','please demonstrate with a concrete example'],['Which word should we use in a sentence?','Which expression would you like to see in a natural example?']),
'clarify':(['I do not understand','explain this again','I am confused','make it clearer','explain it simply','this is unclear'],['could you clarify that point','I did not follow your explanation','please put that differently'],['I am having trouble following','can you simplify what you meant','I need a clearer explanation'],['Which part is unclear?','Tell me which part you found difficult, and we can unpack it.']),
'pause':(['wait a moment','give me time','hold on please','let me think','I need a moment','please wait'],['give me a little more thinking time','can we pause for a moment','I am still considering my answer'],['wait while I think about it','I am not finished yet','just a second please'],['Of course. Take your time.','Certainly. Take the time you need.']),
'stop':(['stop the lesson','end our session','I want to stop','finish the practice now','stop practising','let us end here'],['I would like to finish for today','can we close this lesson','I am done with this activity'],['that is enough practice for now','please end the session','I want to finish today'],['Okay. We can stop here.','Of course. We can finish this session here.']),
'feedback':(['how did I do','give me feedback','was my answer correct','evaluate my answer','tell me my mistakes','check my response'],['could you review my performance','I would like feedback on my attempt','was my response appropriate'],['can you assess my last answer','please tell me how my attempt went','review what I said'],['Let us review your answer together.','I can review the verified text with you, without guessing about pronunciation.']),
}
# Far-away OOS and ambiguous requests; no claims about actual student domain.
OOS={'cal':['turn off the lights','find the nearest bank','book a flight','buy a bicycle','play some music','set an alarm','what is the weather','show me a recipe','open my account','who won the match'],
'dev':['cancel my train booking','what is the stock price','order a pizza for delivery','find the nearest hospital','send a message to my friend','start the washing machine','what time is it in Tokyo','book a hotel room','what is the capital of France','delete my photos','check my bank balance','how tall is the mountain']}
def rows():
    result={k:[] for k in ('fit','cal','dev')}
    for intent,(train,cal,dev,responses) in INTENTS.items():
        for group,phrases in [('fit',train),('cal',cal),('dev',dev)]:
            for i,q in enumerate(phrases):
                for level in LEVELS:
                    # Different levels share an intent; only wording families are split.
                    result[group].append(dict(intent=intent,level=level,text=q,answer=responses[0 if level in ('A1','A2') else 1]))
    return result
def run():
    data=rows()
    keys={k:{r['text'] for r in v} for k,v in data.items()}
    assert not keys['fit']&keys['cal'] and not keys['fit']&keys['dev'] and not keys['cal']&keys['dev']
    unique={k:list({r['text']:r for r in v}.values()) for k,v in data.items()}
    print(json.dumps(dict(event='authored_teacher_seed',counts={k:len(v) for k,v in data.items()},unique_phrases={k:len(v) for k,v in unique.items()},levels=LEVELS,scope='synthetic seed records; not independent student data, not a large distillation corpus')),flush=True)
    features=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2))),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))])
    model=make_pipeline(features,LogisticRegression(C=12,max_iter=1000,random_state=762)).fit([r['text'] for r in unique['fit']],[r['intent'] for r in unique['fit']])
    classes=model.classes_
    def scores(split):
        v=unique[split];x=[r['text'] for r in v]+OOS[split];y=np.array([r['intent'] for r in v]+['OOS']*len(OOS[split]))
        t=time.perf_counter();p=model.predict_proba(x);ms=(time.perf_counter()-t)*1000/len(x)
        z=np.sort(p,axis=1);return y,classes[p.argmax(1)],z[:,-1],z[:,-1]-z[:,-2],ms
    def metrics(s,t,m):
        y,p,conf,margin,ms=s;accept=(conf>=t)&(margin>=m);known=y!='OOS';correct=accept&known&(y==p)
        return dict(known=int(known.sum()),oos=int((~known).sum()),accepted=int(accept.sum()),known_coverage=float((accept&known).sum()/known.sum()),accepted_precision=float(correct.sum()/max(1,accept.sum())),oos_recall=float((~accept&~known).sum()/(~known).sum()),batch_mean_cpu_ms=ms)
    cal,dev=scores('cal'),scores('dev')
    opts=[(float(t),float(m),metrics(cal,t,m)) for t in np.arange(.15,.96,.025) for m in np.arange(0,.61,.05)]
    ok=[z for z in opts if z[2]['accepted_precision']>=.95 and z[2]['oos_recall']>=.9 and z[2]['known_coverage']>=.5]
    t,m,c=max(ok,key=lambda z:z[2]['known_coverage']) if ok else (1.01,1.,metrics(cal,1.01,1.))
    d=metrics(dev,t,m)
    print(json.dumps(dict(experiment='teacher_fast_router_v1',confidence=t,margin=m,cal=c,dev=d,gate=bool(ok and d['accepted_precision']>=.95 and d['oos_recall']>=.9 and d['known_coverage']>=.5),release_eligible=False,scope='small authored wording splits; actions require coordinator validation, no actual pedagogy or latency on device')),flush=True)
if __name__=='__main__':run()
