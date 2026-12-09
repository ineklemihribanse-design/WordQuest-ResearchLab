"""Team2 authored specialist curriculum and FSRS engineering simulations.
All examples generated here: no human quality claim, no private data, no app activation.
"""
import argparse,collections,datetime as dt,math,pathlib,time
import numpy as np
from voice_real_pilot import counts,out,tokens
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
def grammar():
    verbs=[('walk','walks'),('read','reads'),('play','plays'),('cook','cooks'),('work','works'),('sleep','sleeps'),('drive','drives'),('write','writes'),('swim','swims'),('dance','dances'),('listen','listens'),('sing','sings'),('learn','learns'),('visit','visits'),('travel','travels'),('help','helps'),('clean','cleans'),('paint','paints'),('run','runs'),('jump','jumps'),('talk','talks'),('open','opens'),('close','closes'),('watch','watches')]
    nouns=['book','garden','table','window','river','lesson','office','street','shop','museum','station','school','library','market','bridge','park','room','kitchen','village','beach','hotel','theatre','forest','lake']
    places=['at home','at school','in town','after lunch','every morning','on weekends','before dinner','on Mondays','after class','at night','in the afternoon','on holidays']
    def cohort(vs,ns,ps):
        rows=[]
        for base,third in vs:
            for n in ns:
                for p in ps:
                    for subj in ('he','she','it','I','we','they'):
                        correct=third if subj in ('he','she','it') else base
                        bad=base if correct==third else third
                        rows.extend([(f'{subj} {correct} near the {n} {p}',0),(f'{subj} {bad} near the {n} {p}',1)])
                    rows.extend([(f'she can {base} near the {n} {p}',0),(f'they might {base} near the {n} {p}',0),(f'I think that the {n}',0),(f'well maybe near the {n}',0)])
        return list(dict.fromkeys(rows))
    fit=cohort(verbs[:14],nouns[:14],places[:6]);cal=cohort(verbs[14:19],nouns[14:19],places[6:9]);dev=cohort(verbs[19:],nouns[19:],places[9:])
    assert not (set(x for x,_ in fit)&set(x for x,_ in cal)) and not(set(x for x,_ in fit)&set(x for x,_ in dev)) and not(set(x for x,_ in cal)&set(x for x,_ in dev))
    def feat(s):
        t=tokens(s);first=t[0] if t else '';second=t[1] if len(t)>1 else ''
        return dict(subject=first,third=first in ('he','she','it'),plural=first in ('i','we','they'),verb_s=second.endswith('s'),verb_aux=second in ('can','might','think','may','must','do','does','has','have','am','are','is'),pair=first+'|'+str(second.endswith('s')),fragment=len(t)<5 or first=='well')
    for cap in (1024,4096,len(fit)):
        selected=np.random.default_rng(762).permutation(len(fit))[:cap];start=time.monotonic()
        m=make_pipeline(DictVectorizer(),LogisticRegression(C=1,max_iter=200,random_state=762))
        m.fit([feat(fit[i][0]) for i in selected],[fit[i][1] for i in selected])
        y=[y for _,y in cal];p=m.predict_proba([feat(x) for x,_ in cal])[:,1]
        opts=[(t,counts(y,p>=t)) for t in (.5,.7,.85,.95,.99)]
        good=[(t,r) for t,r in opts if (r['precision'] or 0)>=.95 and r['tp']>=20 and r['far']<=.05]
        t,r=max(good or opts,key=lambda z:z[1]['f1'] or 0)
        ep=m.predict_proba([feat(x) for x,_ in dev])[:,1]
        out(dict(experiment='grammar_structured_agreement',fit_records=cap,cal_records=len(cal),dev_records=len(dev),training_s=time.monotonic()-start,cal_gate=bool(good),threshold=t,cal=r,dev=counts([y for _,y in dev],ep>=t),scope='authored templates, held-out verbs/nouns/time phrases; narrow agreement detection only, no real learner or general grammar claim'))
def teacher():
    # Train a constrained response-action router on authored teacher scenarios.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    # Group by phrase family; distinct held-out wording.
    families={
      'repeat':['say that again','repeat it please','could you repeat the sentence','one more time','can I hear it again','please tell me once more'],
      'slow':['speak more slowly','slow down a little','you are talking too fast','could you lower your speed','not so quickly please','I need slower speech'],
      'meaning':['what does it mean','explain this word','what is the meaning','define this for me','I do not know this expression','what is that word about'],
      'hint':['give me a hint','help me find the answer','can you give a clue','I need a little help','point me in the right direction','help without the answer'],
      'continue':['let us keep talking','ask another question','continue the lesson','next question please','we can move on','carry on with our conversation'],
      'clarify':['I do not understand','I am confused','that is unclear','could you explain differently','I cannot follow','this makes no sense to me']}
    fit=[];cal=[];dev=[]
    contexts=['please','teacher','Lena','for this exercise','if you can','a little','right now','today']
    for y,phrases in families.items():
        for i,p in enumerate(phrases):
            target=fit if i<4 else cal if i==4 else dev
            for suffix in contexts:target.append((p+' '+suffix,y))
    m=make_pipeline(FeatureUnion([('w',TfidfVectorizer(ngram_range=(1,2))),('c',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))]),LogisticRegression(C=10,max_iter=300,random_state=762))
    start=time.monotonic();m.fit([x for x,_ in fit],[y for _,y in fit])
    def predict(rows,t):
        p=m.predict_proba([x for x,_ in rows]);pred=m.classes_[p.argmax(1)];accepted=p.max(1)>=t
        correct=pred==np.array([y for _,y in rows]);tp=int((correct&accepted).sum());fp=int((~correct&accepted).sum())
        return dict(tp=tp,fp=fp,fn=len(rows)-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/len(rows))
    opts=[(t,predict(cal,t)) for t in (.3,.5,.7,.9)]
    good=[(t,r) for t,r in opts if (r['precision'] or 0)>=.95 and r['tp']>=5]
    t,r=max(good or opts,key=lambda z:z[1]['recall'])
    out(dict(experiment='lena_action_router',fit=len(fit),cal=len(cal),dev=len(dev),train_seconds=time.monotonic()-start,threshold=t,cal_gate=bool(good),cal_metrics=r,dev_metrics=predict(dev,t),scope='authored phrase-family split; not real learner intents'))
    def gate(active,verified,diagnosis):
        if active:return 'WAIT'
        if diagnosis and not verified:return 'CLARIFY'
        return 'RESPOND'
    passed=0
    for active in (False,True):
        for verified in (False,True):
            for diagnosis in (False,True):
                expected='WAIT' if active else 'CLARIFY' if diagnosis and not verified else 'RESPOND'
                assert gate(active,verified,diagnosis)==expected;passed+=1
    out(dict(experiment='lena_deterministic_safety_gate',checks=passed,passed=passed,scope='standalone policy fixture, not application integration'))
def learning():
    from fsrs import Scheduler,Card,Rating
    from scipy.optimize import minimize
    rng=np.random.default_rng(762)
    # Simulated independent learner trajectories, chronological evaluation.
    fit=[];dev=[]
    for person in range(90):
        strength=rng.uniform(.6,1.4);last=0
        for correct in range(1,21):
            delay=int(rng.integers(1,31));half=strength*(2+correct)**1.3
            y=int(rng.random()<2**(-delay/half));row=(correct,delay,y)
            (fit if person<60 else dev).append(row)
    x=np.array(fit);z=np.array(dev)
    def prob(rows,w):return np.clip(2**(-rows[:,1]/2**(w[0]+w[1]*np.log2(rows[:,0]+1))),1e-6,1-1e-6)
    def loss(rows,w):
        p=prob(rows,w);y=rows[:,2];return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))
    start=time.monotonic();w=minimize(lambda w:loss(x,w),[1.,1.],method='BFGS').x
    out(dict(experiment='hlr_simulated',fit=len(x),dev=len(z),training_s=time.monotonic()-start,log_loss=loss(z,w),brier=float(np.mean((prob(z,w)-z[:,2])**2)),scope='synthetic trajectories only'))
    scheduler=Scheduler(enable_fuzzing=False)
    base=dt.datetime(2026,1,1,tzinfo=dt.timezone.utc);reviews=0;fail=0;intervals=[]
    for seed in (762,763,764):
        rng=np.random.default_rng(seed)
        for i in range(100):
            card=Card(due=base)
            now=base
            for j in range(20):
                rating=Rating.Good if rng.random()>.15 else Rating.Again
                card,log=scheduler.review_card(card,rating,review_datetime=now)
                delta=(card.due-now).total_seconds()
                fail+=int(delta<=0);intervals.append(delta/86400);reviews+=1;now=card.due
    out(dict(experiment='fsrs_scheduler_stress',reviews=reviews,invalid_intervals=fail,median_days=float(np.median(intervals)),scope='actual FSRS algorithm on simulated reviews; no human retention comparison'))
def voice():
    import tempfile,re,torch
    from kokoro import KModel,KPipeline
    from huggingface_hub import HfApi
    from endpoint_voice_pilot import verified_file
    from voice_real_pilot import license_is
    torch.set_num_threads(1)
    repo='hexgrad/Kokoro-82M';revision='f3ff3571791e39611d31c381e3a41a3af07b4987'
    meta=HfApi(token=False).model_info(repo,revision=revision,files_metadata=True)
    assert license_is(meta.card_data.license,'apache-2.0')
    texts=['Good job! Let us try another example.','Take your time. What did you do yesterday?','The past tense of go is went. Can you use it in a sentence?','That is a good question. Let me explain the difference.']
    with tempfile.TemporaryDirectory() as work:
        p=pathlib.Path(work)
        config,_=verified_file(repo,meta,'config.json',p);weights,h=verified_file(repo,meta,'kokoro-v1_0.pth',p)
        model=KModel(repo_id=repo,config=config,model=weights).cpu().eval()
        for lang,name in [('a','af_bella'),('b','bf_emma')]:
            path,vh=verified_file(repo,meta,'voices/'+name+'.pt',p)
            pack=torch.load(path,map_location='cpu',weights_only=True)
            pipe=KPipeline(lang_code=lang,repo_id=repo,model=model,device='cpu')
            with torch.inference_mode():list(pipe('Hello.',voice=pack,speed=1.0))
            for mode in ('whole','clauses'):
                times=[];dur=[];first=[];clipped=0
                for text in texts:
                    parts=[text] if mode=='whole' else [s.strip() for s in re.split(r'(?<=[.!?])\s+',text) if s.strip()]
                    start=time.perf_counter();n=0
                    with torch.inference_mode():
                        for part in parts:
                            for _,_,audio in pipe(part,voice=pack,speed=1.0):
                                if n==0:first.append(time.perf_counter()-start)
                                arr=audio.detach().cpu().numpy()
                                assert np.isfinite(arr).all()
                                n+=len(arr);clipped+=int((np.abs(arr)>=1).sum())
                    assert n>0
                    times.append(time.perf_counter()-start);dur.append(n/24000)
                out(dict(experiment='kokoro_clause_latency',voice=name,mode=mode,model_sha256=h,voice_sha256=vh,clips=len(texts),first_p95_ms=float(np.percentile(first,95)*1000),rtf=sum(times)/sum(dur),clipped_samples=clipped,scope='warmed CPU, 4 authored prompts, no MOS or Android claim'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['grammar','teacher','learning','voice'],required=True);a=p.parse_args()
    globals()[a.track]();out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
