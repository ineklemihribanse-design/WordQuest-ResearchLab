"""Research-only 12 grammar detectors, AEC3 and streaming policy fixtures.
Grammar is authored templates, AEC3 uses actual clean speech with simulated echo.
No device, teacher-rated grammar or real-room claims.
"""
import argparse,collections,math,pathlib,hashlib,io,time,random
import numpy as np
from voice_real_pilot import counts,out,tokens
def grammar():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline,FeatureUnion
    # Independent lexical groups for fit, calibration, development. Every pair
    # contains one deliberately wrong form and a grammatical counterpart.
    templates=[
      ('agreement','They visit the {n}.','They visits the {n}.'),
      ('tense','Yesterday I visited the {n}.','Yesterday I visit the {n}.'),
      ('article','I bought an {v} {n}.','I bought a {v} {n}.'),
      ('preposition','I arrived at the {n}.','I arrived to the {n}.'),
      ('plural','There are two {p}.','There are two {n}.'),
      ('pronoun','I gave him the {n}.','I gave he the {n}.'),
      ('auxiliary','Does she need the {n}?','Do she need the {n}?'),
      ('modal','She can see the {n}.','She can sees the {n}.'),
      ('word_order','Where is the {n}?','Where the {n} is?'),
      ('conditional','If I had time, I would visit the {n}.','If I had time, I would to visit the {n}.'),
      ('conjunction','Although it rained, I visited the {n}.','Although it rained, but I visited the {n}.'),
      ('verb_form','I enjoy visiting the {n}.','I enjoy visit the {n}.')]
    # These intentionally narrow templates cannot establish general grammar.
    nouns=['museum','garden','library','station','market','hotel','school','office','park','shop','theatre','bridge','village','restaurant','church','farm','factory','beach','island','airport','castle','harbour','college','stadium','hospital','cafe','gallery','warehouse','cinema','palace']
    vowels=['old','empty','excellent','unusual','interesting','ancient']
    suffix=['',' today',' in the morning',' after class',' this week',' on Monday',' before lunch']
    def make(ns,vs,ts):
        data={}
        for kind,good,bad in templates:
            rows=[]
            for n in ns:
                for v in vs:
                    plural=n+'es' if n.endswith(('ch','sh','s','x')) else n+'s'
                    for tail in ts:
                        for text,label in [(good,0),(bad,1)]:
                            s=text.format(n=n,p=plural,v=v);s=s[:-1]+tail+s[-1];rows.append((s,label))
            data[kind]=list(dict.fromkeys(rows))
        return data
    fit=make(nouns[:18],vowels[:3],suffix[:3]);cal=make(nouns[18:24],vowels[3:4],suffix[3:5]);dev=make(nouns[24:],vowels[4:],suffix[5:])
    for kind in fit:
        # Other grammar families and disfluencies are negatives for this specialist.
        def rows(d,negatives):
            a=d[kind]+[(s,0) for k,v in d.items() if k!=kind for s,y in v if y==0]
            a+= [(s,0) for s in negatives]
            return list(dict.fromkeys(a))
        a=rows(fit,['Um, let me think.','Could you repeat that?','I am not sure yet.'])
        b=rows(cal,['Well, maybe later.','Please say that again.','I need a moment.'])
        c=rows(dev,['Hmm, one second.','What was the question?','I cannot decide.'])
        sets=[{x.casefold().strip() for x,y in r} for r in (a,b,c)]
        assert not any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))),'cross-split exact duplicate'
        assert all(len({y for text,y in r if text==x})==1 for r in (a,b,c) for x in {x for x,y in r}),'conflicting labels'
        assert not set(x for x,y in fit[kind])&set(x for x,y in dev[kind])
        m=make_pipeline(FeatureUnion([('w',TfidfVectorizer(ngram_range=(1,3))),('c',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))]),LogisticRegression(C=10,class_weight='balanced',random_state=762,max_iter=300))
        t0=time.monotonic();m.fit([x for x,y in a],[y for x,y in a]);elapsed=time.monotonic()-t0
        cp=m.predict_proba([x for x,y in b])[:,1];dp=m.predict_proba([x for x,y in c])[:,1]
        grid=[(t,counts([y for x,y in b],cp>=t)) for t in (.5,.7,.85,.95,.99)]
        ok=[(t,r) for t,r in grid if (r['precision'] or 0)>=.95 and r['tp']>=5]
        t,r=max(ok or grid,key=lambda z:z[1]['f1'] or 0)
        out(dict(experiment='grammar_'+kind,fit=len(a),cal=len(b),dev=len(c),train_s=elapsed,threshold=t,cal_gate=bool(ok),cal_metrics=r,dev_metrics=counts([y for x,y in c],dp>=t),scope='narrow authored patterns; templates shared, lexemes disjoint; not human grammar validation'))
def aec(work):
    from pywebrtc_audio import AudioProcessor
    from model_upgrade_queue import cohort
    from scipy.signal import lfilter
    rows=cohort(work);results=collections.defaultdict(list)
    def power(x):return float(np.mean(x*x))
    def db(a,b):return 10*math.log10(max(a,1e-12)/max(b,1e-12))
    for idx in range(min(24,len(rows)-1)):
        far=rows[idx][0];near=rows[idx+1][0]
        n=min(len(far),len(near))//160*160
        if n<16000:continue
        far=far[:n].astype('float32')*.6;near=near[:n].astype('float32')*.6
        for delay in (40,80):
            d=delay*16;h=np.zeros(d+641);h[d]=.65;h[d+160]=.18;h[d+640]=.10
            echo=lfilter(h,[1],far).astype('float32')
            for double in (False,True):
                truth=near if double else np.zeros(n,dtype='float32')
                # Prefix first second with echo only for adaptation when possible.
                truth=truth.copy();truth[:16000]=0
                mic=np.clip(truth+echo,-1,1).astype('float32')
                for ns in (False,True):
                    ap=AudioProcessor(sample_rate=16000,echo_cancellation=True,noise_suppression=ns,auto_gain_control=False,stream_delay_ms=delay)
                    t=time.perf_counter();outx=[]
                    for j in range(0,n,160):outx.append(np.asarray(ap.process(mic[j:j+160].copy(),far[j:j+160].copy()),dtype='float32'))
                    y=np.concatenate(outx);assert y.shape==mic.shape and np.isfinite(y).all()
                    cut=min(16000,n//2);err=power((y-truth)[cut:]);base=power((mic-truth)[cut:])
                    results[(delay,double,ns)].append((db(base,err),time.perf_counter()-t,n/16000))
    for (delay,double,ns),v in results.items():
        out(dict(experiment='aec3_real_speech_simulated_echo',delay_ms=delay,double_talk=double,noise_suppression=ns,clips=len(v),median_error_reduction_db=float(np.median([r[0] for r in v])),rtf=sum(r[1] for r in v)/sum(r[2] for r in v),scope='actual read speech, artificial room impulse; not real room, Android or ERLE in double talk'))
    assert results
def integration():
    from live_policy_regression import Session
    def listening():
        s=Session();assert s.open(1);k=s.speech(1,True,False);assert k;return s,k
    def thinking():
        s,k=listening();assert s.pause(k) and s.complete(k,True);return s,k
    def speaking():
        s,k=thinking();assert s.accept_transcript(k,'I like books',True,True);assert s.reply(k,'Good.');return s,k
    def scenario(name,fn):
        start=time.monotonic();fn();out(dict(experiment='integration_policy_fixture',scenario=name,passed=True,elapsed_s=time.monotonic()-start,scope='state-machine test, not audio pipeline or device'))
    def echo():
        s,k=speaking();assert s.speech(1,True,True) is None and s.chunk(k,0)
    def noise():
        s,k=listening();assert s.speech(1,False,False) is None and s.key==k
    def barge():
        s,k=speaking();assert s.chunk(k,0);new=s.speech(1,True,False);assert new!=k and not s.chunk(k,1)
    def pause():
        s,k=listening();assert s.pause(k);assert not s.complete(k,False);assert not s.reply(k,'premature')
    def wrong():
        s,k=thinking();assert s.accept_transcript(k,'He go',True,True);assert not s.reply(k,'x',[('fake',3,5,'goes','He go')])
    def fast():
        s,k=listening()
        for i in range(1000):
            old=k;k=s.speech(1,True,False);assert not s.complete(old,True)
    def offline():
        s,k=thinking();assert not s.reply(k,'unverified fallback')
    def memory():
        s,k=thinking();assert s.accept_transcript(k,'x',True,True);assert s.learn(k,'e',True);assert not s.learn(k,'e',True)
    def disconnect():
        s,k=speaking();s.close();assert not s.chunk(k,0)
    def long():
        s=Session();assert s.open(1)
        for i in range(3600):
            k=s.speech(1,True,False);assert s.pause(k) and s.complete(k,True);assert s.accept_transcript(k,'x',True,True) and s.reply(k,'y') and s.chunk(k,0)
    def bounded():
        s,k=speaking();assert not s.chunk(k,1000000);assert s.chunk(k,0)
    def switch():
        s,k=speaking();s.close();assert s.open(2);assert not s.chunk(k,0)
    for name,fn in [('echo',echo),('noise',noise),('barge_in',barge),('hesitation',pause),('unverified_grammar',wrong),('rapid_turns',fast),('offline_fallback_policy',offline),('memory_dedup',memory),('disconnect',disconnect),('3600_logical_turns',long),('invalid_chunk',bounded),('session_switch',switch)]:scenario(name,fn)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['grammar','aec','integration'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.track=='aec':aec(a.work)
    else:globals()[a.track]()
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
