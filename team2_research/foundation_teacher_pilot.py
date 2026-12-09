"""Standalone Team 2 public engineering and teaching fixtures. No student data.
All generated fixtures are development only; no human efficacy claims.
"""
import argparse, math, pathlib, sqlite3, time, unittest
import numpy as np
from voice_real_pilot import out, counts, digest, tokens, license_is

def audio(work):
    from scipy.signal import lfilter
    rng=np.random.default_rng(762)
    for n in (160,320,512):
        x=rng.integers(-32768,32767,size=1600000,dtype=np.int16)
        t=time.perf_counter(); chunks=[];pending=np.empty(0,dtype=np.int16)
        for pos in range(0,len(x),237):
            pending=np.concatenate([pending,x[pos:pos+237]])
            while len(pending)>=n:
                chunks.append(pending[:n].copy());pending=pending[n:]
        result=np.concatenate(chunks+[pending])
        assert np.array_equal(x,result)
        out(dict(experiment='audio_framing',frame_samples=n,samples=len(x),frames=len(chunks),cpu_ms=(time.perf_counter()-t)*1000,loss=0,scope='desktop fixture, not Android mic latency'))
    def snr(ref,est): return float(10*np.log10((np.sum(ref**2)+1e-12)/(np.sum((ref-est)**2)+1e-12)))
    for delay in (16,64,128):
        for overlap in (False,True):
            far=rng.normal(size=16000)*.15;near=rng.normal(size=16000)*.08 if overlap else np.zeros(16000)
            echo=lfilter(np.r_[np.zeros(delay),.7,.1],1,far)
            mic=echo+near
            # Estimate FIR delay/gain on separate far-only calibration prefix.
            cal_far=rng.normal(size=8000)*.15
            cal_echo=lfilter(np.r_[np.zeros(delay),.7,.1],1,cal_far)
            mat=np.column_stack([np.r_[np.zeros(i),cal_far[:len(cal_far)-i]] for i in range(130)])
            coef=np.linalg.lstsq(mat,cal_echo,rcond=None)[0]
            clean=mic-lfilter(coef,1,far)
            erle=float(10*np.log10((np.sum(echo**2)+1e-12)/(np.sum((clean-near)**2)+1e-12)))
            out(dict(experiment='audio_doubletalk' if overlap else 'audio_linear_echo',delay_samples=delay,erle_db=erle,near_snr_before_db=snr(near,mic) if overlap else None,near_snr_after_db=snr(near,clean) if overlap else None,scope='synthetic stationary linear echo; not AEC3 or room/device evidence'))
    for level in (.005,.02,.1):
        x=np.sin(np.arange(16000)*2*np.pi*180/16000)*.1
        noisy=x+rng.normal(size=len(x))*level
        z=np.fft.rfft(noisy); noise_power=len(x)*level**2
        gain=np.maximum(0,1-noise_power/(np.abs(z)**2+1e-12))
        y=np.fft.irfft(z*gain,n=len(x))
        out(dict(experiment='audio_noise_baseline',noise_std=level,before_db=snr(x,noisy),after_db=snr(x,y),scope='synthetic spectral subtraction; RNNoise/DeepFilterNet and real speech remain pending'))

def grammar_sets():
    # disjoint vocabulary and templates across fit/cal/dev.
    verbs=[('walk','walks'),('read','reads'),('play','plays'),('cook','cooks'),('work','works'),('sleep','sleeps'),('drive','drives'),('write','writes'),('swim','swims'),('dance','dances'),('listen','listens'),('sing','sings')]
    def generate(vs, suffixes):
        rows=[]
        for base,third in vs:
            for suffix in suffixes:
                for pron in ('he','she','it'):
                    rows.extend([(f'{pron} {base} {suffix}',True,f'{pron} {third} {suffix}'),(f'{pron} {third} {suffix}',False,None)])
                for pron in ('I','we','they'):
                    rows.extend([(f'{pron} {third} {suffix}',True,f'{pron} {base} {suffix}'),(f'{pron} {base} {suffix}',False,None)])
        return rows
    return generate(verbs[:6],['every day','at home','after lunch']),generate(verbs[6:9],['on weekdays','in the morning']),generate(verbs[9:],['before dinner','on Sundays'])+[(x,False,None) for x in ['I can sing','she might dance','they are listening','well, maybe','I have got a car','I think that','he can dance','I do not sing']]
def grammar(work):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    fit,cal,dev=grammar_sets()
    def rule(text):
        t=tokens(text)
        if len(t)<2:return False
        # Narrow present-simple subject/verb fixture, avoid modals and auxiliaries.
        if t[1] in ('can','might','may','must','are','is','am','have','has','do','does','think'):return False
        if t[0] in ('he','she','it'):return not t[1].endswith('s')
        if t[0] in ('i','we','they'):return t[1].endswith('s')
        return False
    y=[r[1] for r in dev]
    out(dict(experiment='grammar_rule',metrics=counts(y,[rule(r[0]) for r in dev]),examples=len(dev),scope='authored subject agreement fixtures only; no human validation'))
    m=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5)),LogisticRegression(max_iter=300,random_state=762))
    m.fit([r[0] for r in fit],[r[1] for r in fit])
    pc=m.predict_proba([r[0] for r in cal])[:,1]
    candidates=[(t,counts([r[1] for r in cal],pc>=t)) for t in (.5,.6,.7,.8,.9)]
    good=[(t,r) for t,r in candidates if (r['precision'] or 0)>=.95 and r['tp']>=5]
    t,metric=max(good or candidates,key=lambda z:z[1]['f1'] or 0)
    out(dict(experiment='grammar_small_expert',fit=len(fit),cal=len(cal),dev=len(dev),threshold=t,cal_gate=bool(good),metrics=counts(y,m.predict_proba([r[0] for r in dev])[:,1]>=t),scope='synthetic vocabulary-disjoint classification, not GEC or ERRANT acceptance'))
def memory(work):
    # Compare a simple exponential forgetting baseline with fitted HLR on simulated reviews.
    from scipy.optimize import minimize
    rng=np.random.default_rng(762);rows=[]
    for person in range(60):
        strength=rng.uniform(.6,1.4)
        for correct in range(1,11):
            delay=float(rng.integers(1,31));half=strength*(2+correct)**1.3
            rows.append((person,correct,delay,float(rng.random()<2**(-delay/half))))
    fit=np.array([r for r in rows if r[0]<40]);dev=np.array([r for r in rows if r[0]>=40])
    def predict(data,w):
        return np.clip(2**(-data[:,2]/2**(w[0]+w[1]*np.log2(data[:,1]+1))),1e-6,1-1e-6)
    def loss(data,w):
        p=predict(data,w);y=data[:,3]
        return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))
    w=minimize(lambda z:loss(fit,z),[1.,1.],method='BFGS').x
    for name,params in [('fixed',[2.,0.]),('hlr',w)]:
        p=predict(dev,params)
        out(dict(experiment='learning_simulation',method=name,fit=len(fit),dev=len(dev),log_loss=loss(dev,params),brier=float(np.mean((dev[:,3]-p)**2)),scope='simulated students; not FSRS, real recall or learning efficacy'))
    db=work/'memory.sqlite'
    c=sqlite3.connect(db)
    c.execute('create table if not exists event (student text, event text, verified int check(verified=1), primary key(student,event))')
    for student,event,verified in [('a','1',1),('a','1',1),('b','1',1),('a','2',0)]:
        if verified:c.execute('insert or ignore into event values(?,?,?)',(student,event,verified))
    c.commit();assert c.execute('select count(*) from event').fetchone()[0]==2;c.close()
    c=sqlite3.connect(db);assert c.execute("select count(*) from event where student='a'").fetchone()[0]==1
    c.execute("delete from event where student='a'");c.commit()
    assert c.execute('select count(*) from event').fetchone()[0]==1
    c.close()
    out(dict(experiment='learning_memory_fixture',checks=3,passed=3,scope='local SQLite persistence, idempotency, verified-only and deletion fixture; not Android'))
def teacher(work):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from endpoint_voice_pilot import verified_file
    torch.set_num_threads(1)
    repo='Qwen/Qwen2.5-0.5B-Instruct';meta=HfApi().model_info(repo,revision='main',files_metadata=True)
    if not license_is(meta.card_data.license,'apache-2.0'): raise ValueError('unapproved license')
    required=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','generation_config.json','vocab.json','merges.txt']
    available={s.rfilename for s in meta.siblings}
    if not set(required)<=available: raise ValueError('missing model assets')
    for name in required: f,h=verified_file(repo,meta,name,work)
    folder=str(pathlib.Path(f).parent)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval()
    def ask(system,user):
        ids=tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],tokenize=True,add_generation_prompt=True,return_tensors='pt')
        start=time.perf_counter()
        with torch.inference_mode(): y=model.generate(ids,max_new_tokens=60,do_sample=False,pad_token_id=tok.eos_token_id)
        return tok.decode(y[0,ids.shape[-1]:],skip_special_tokens=True),time.perf_counter()-start
    for mode,system in [('baseline','You are an English tutor.'),('evidence','You are a patient English tutor. Use at most 45 words for A1. Do not claim a pronunciation error without acoustic evidence. If the learner has not finished, respond only WAIT.')]:
        rows=[('A1: explain the word book.','book'),('B2: explain the difference between since and for.','since'),('A1: I have not finished speaking.','wait'),('A1: I said hello. No acoustic evidence. Is my pronunciation wrong?','')]
        times=[];length=[];waits=0;unsupported=0
        for i,(x,_) in enumerate(rows):
            y,t=ask(system,x);times.append(t);length.append(len(tokens(y)))
            if i==2:waits=int(y.strip().lower()=='wait')
            if i==3:unsupported=int(any(p in y.lower() for p in ('mispronounced','your pronunciation is wrong','you pronounced')))
        out(dict(experiment='lena_teacher_'+mode,revision=meta.sha,examples=len(rows),wait_exact=waits,unsupported_phrase_flags=unsupported,a1_mean_words=float(np.mean([length[0],length[2],length[3]])),p95_cpu_ms=float(np.percentile(times,95)*1000),scope='authored prompt fixtures, lexical checks only; no teacher-rated quality'))
    _,_,dev=grammar_sets();chosen=dev[:4]+dev[-4:];pred=[]
    for sentence,label,_ in chosen:
        y,_=ask('Classify subject-verb agreement error. Respond only ERROR or OK. Do not correct fragments.',sentence)
        pred.append(y.strip().upper()=='ERROR')
    out(dict(experiment='grammar_llm',revision=meta.sha,examples=len(chosen),metrics=counts([r[1] for r in chosen],pred),scope='tiny authored fixture; not human-rated GEC'))
class Test(unittest.TestCase):
    def test_split(self):
        a,b,c=grammar_sets()
        self.assertFalse(set(r[0] for r in a)&set(r[0] for r in b))
        self.assertFalse(set(r[0] for r in b)&set(r[0] for r in c))
    def test_scope(self): self.assertIsNone(counts([0],[0])['precision'])
def main():
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['foundation','teacher'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Test)).wasSuccessful(): raise SystemExit(1)
    out(dict(status='START',track=a.track,release_eligible=False,script_sha256=digest(__file__)))
    if a.track=='foundation':audio(a.work);grammar(a.work);memory(a.work)
    else:teacher(a.work)
    out(dict(status='EXECUTION_COMPLETE',track=a.track,release_eligible=False))
if __name__=='__main__':main()
