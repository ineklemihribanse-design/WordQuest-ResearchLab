"""DuplexLab end-to-end CPU playback simulation and fast teacher.
Actual Zipformer + Kokoro inference, authored prompts and synthetic spoken requests.
Not a hardware/learner/MOS test. No speculative response is played before final commit.
"""
import argparse,pathlib,time,collections,threading
import numpy as np
from voice_real_pilot import out,tokens,license_is
from model_upgrade_queue import model_assets
from streaming_zipformer_queue import verify_file
from live_policy_regression import Session
RESPONSES={'repeat':'Of course. Let us repeat the last sentence.','slow':'I will speak more slowly.','hint':'Let us look at the first part together.','continue':'Let us try another question.','meaning':'Which word would you like me to explain?','clarify':'Could you tell me which part is unclear?'}
def fast_teacher():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion,make_pipeline
    from sklearn.linear_model import LogisticRegression
    families={
      'repeat':['say it again','repeat that please','one more time','could you say it once more','can I hear that again','please repeat the sentence'],
      'slow':['slow down','speak more slowly','not so fast','could you speak a little slower','you are speaking too quickly','please reduce your speaking speed'],
      'hint':['give me a hint','can I have a clue','help me find the answer','a little help please','give me a small clue','do not tell me the answer yet'],
      'continue':['next question please','let us move on','continue the lesson','ask another question','let us keep going','can we try the next one'],
      'meaning':['what does that mean','define that word','explain this expression','what is the meaning of this','what does this word mean','I do not know this word'],
      'clarify':['I am confused','I do not understand','this is unclear','can you explain differently','I cannot follow the explanation','I did not understand that part'],
      'other':['I went to the market','I have two sisters','the sky is blue','I play football every day','yesterday it was raining','my favorite food is rice']}
    rows=[[],[],[]]
    for y,v in families.items():
        for i,s in enumerate(v):
            dest=rows[0 if i<4 else 1 if i==4 else 2]
            for suffix in ('',' please',' Lena',' for this lesson'):dest.append((s+suffix,y))
    m=make_pipeline(FeatureUnion([('w',TfidfVectorizer(ngram_range=(1,2))),('c',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))]),LogisticRegression(C=10,max_iter=300,random_state=762))
    start=time.monotonic();m.fit([x for x,y in rows[0]],[y for x,y in rows[0]]);elapsed=time.monotonic()-start
    def score(rows,t):
        p=m.predict_proba([x for x,y in rows]);pred=m.classes_[p.argmax(1)];accepted=(p.max(1)>=t)&(pred!='other');truth=np.array([y for x,y in rows]);correct=(pred==truth)&(truth!='other')
        tp=int((correct&accepted).sum());fp=int((~correct&accepted).sum());known=int((truth!='other').sum())
        return dict(tp=tp,fp=fp,fn=known-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/known,unknown_accept=int((accepted&(truth=='other')).sum()))
    opts=[(t,score(rows[1],t)) for t in (.3,.5,.7,.9,.95)]
    ok=[(t,r) for t,r in opts if (r['precision'] or 0)>=.95 and r['unknown_accept']==0 and r['tp']>=5]
    t,r=max(ok or opts,key=lambda z:(z[1]['precision'] or 0,z[1]['recall']))
    out(dict(experiment='duplex_lena_fast',fit_records=len(rows[0]),cal_records=len(rows[1]),dev_records=len(rows[2]),threshold=t,cal_gate=bool(ok),cal=r,dev=score(rows[2],t),train_seconds=elapsed,scope='authored requests; phrase families separated; no human teacher validation'))
    # No fast path if calibration fails. Unknown/low-confidence route to clarification.
    def route(text):
        p=m.predict_proba([text])[0];k=m.classes_[p.argmax()]
        return k if ok and k in RESPONSES and p.max()>=t else 'clarify'
    return route
def kokoro_engine(work,threads):
    import sherpa_onnx as so
    from huggingface_hub import HfApi
    api=HfApi(token=False);repo='csukuangfj/kokoro-multi-lang-v1_0';m=api.model_info(repo,revision='f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b',files_metadata=True)
    names=['model.onnx','voices.bin','tokens.txt','lexicon-us-en.txt']+[s.rfilename for s in m.siblings if s.rfilename.startswith('espeak-ng-data/')]
    f={n:verify_file(api,repo,m,n,work,'model') for n in names};base=f['model.onnx'].parent
    cfg=so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=so.OfflineTtsKokoroModelConfig(model=str(f['model.onnx']),voices=str(f['voices.bin']),tokens=str(f['tokens.txt']),data_dir=str(base/'espeak-ng-data'),lexicon=str(f['lexicon-us-en.txt']),lang='en-us'),num_threads=threads,provider='cpu'),max_num_sentences=1)
    assert cfg.validate()
    tts=so.OfflineTts(cfg);warm=tts.generate('Hello.',sid=0,speed=1.);assert len(warm.samples)>0
    return tts
def zipformer(work):
    import sherpa_onnx as so
    from huggingface_hub import HfApi
    api=HfApi(token=False);repo='csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26';m=api.model_info(repo,revision='672fbf1b30579d6585301139bb363f42a0ad4a24',files_metadata=True)
    assert license_is(m.card_data.license,'apache-2.0')
    names=[s.rfilename for s in m.siblings];f={}
    for part in ('encoder','decoder','joiner'):
        cand=[n for n in names if pathlib.PurePosixPath(n).name.startswith(part+'-') and 'chunk-16-left-128' in n and n.endswith('.int8.onnx')]
        if not cand and part=='decoder':cand=[n for n in names if pathlib.PurePosixPath(n).name.startswith('decoder-') and n.endswith('.onnx') and 'chunk-16-left-128' in n]
        assert len(cand)==1
        f[part]=str(verify_file(api,repo,m,cand[0],work,'model'))
    f['tokens']=str(verify_file(api,repo,m,'tokens.txt',work,'model'))
    return so.OnlineRecognizer.from_transducer(**f,num_threads=1,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',provider='cpu')
def pipeline(work):
    from scipy.signal import resample_poly
    from model_upgrade_queue import cohort
    route=fast_teacher();tts=kokoro_engine(work,1);asr=zipformer(work)
    cache={}
    for k,v in RESPONSES.items():
        a=tts.generate(v,sid=0,speed=1.);cache[k]=np.asarray(a.samples,dtype='float32')
    # Actual public speech, treated as generic unknowns; no claim of correct teaching.
    clips=[x for x,_ in cohort(work)[:24]]
    prompts=['Could you repeat that?','Please speak more slowly.','Can I have a hint?','Let us move on.','What does that word mean?','I cannot follow the explanation.']
    for prompt in prompts:
        a=tts.generate(prompt,sid=1,speed=1.);assert a.sample_rate==24000
        clips.append(resample_poly(np.asarray(a.samples,dtype='float32'),2,3).astype('float32'))
    for packet in (20,80):
        for mode in ('uncached','cached'):
            asr_final=[];post_end=[];first_position=[];processing=[];blocked=0;played=0;counts_route=collections.Counter();backlog=[]
            for i,x in enumerate(clips):
                session=Session();assert session.open(i+1);k=session.speech(i+1,True,False);stream=asr.create_stream()
                first=None;total=0.;virtual_finish=0.;n=16*packet
                for j in range(0,len(x),n):
                    arrival=min(j+n,len(x))/16000
                    start=time.perf_counter();stream.accept_waveform(16000,x[j:j+n])
                    while asr.is_ready(stream):asr.decode_stream(stream)
                    partial=asr.get_result(stream);spent=time.perf_counter()-start;total+=spent;virtual_finish=max(virtual_finish,arrival)+spent
                    if partial.strip() and first is None:first=virtual_finish
                    # Partial text is deliberately not committed to learning or playback.
                    assert session.phase=='LISTEN'
                # Ground truth clip boundary for instrumented CPU budget, not an endpoint model.
                end=len(x)/16000;start=time.perf_counter()
                stream.accept_waveform(16000,np.zeros(4800,dtype='float32'));stream.input_finished()
                while asr.is_ready(stream):asr.decode_stream(stream)
                text=asr.get_result(stream);final=time.perf_counter()-start
                if first is not None:first_position.append(first*1000)
                processing.append((total+final)/(len(x)/16000));backlog.append(max(0,virtual_finish-end)*1000);asr_final.append(final*1000)
                assert session.pause(k) and session.complete(k,True)
                # ASR output can route only a generic neutral reply, never a correction.
                # Here "verified" means finalized stream fixture, not human transcript truth.
                if not text.strip():blocked+=1;continue
                assert session.accept_transcript(k,text,True,True)
                start=time.perf_counter();action=route(text);counts_route[action]+=1
                if mode=='cached':pcm=cache[action]
                else:pcm=np.asarray(tts.generate(RESPONSES[action],sid=0,speed=1.).samples,dtype='float32')
                assert len(pcm)>0 and np.isfinite(pcm).all()
                assert session.reply(k,RESPONSES[action]) and session.chunk(k,0);played+=1
                post_end.append(max(0,virtual_finish-end)*1000+final*1000+(time.perf_counter()-start)*1000)
                # Simulated interruption must reject remaining chunks.
                new=session.speech(i+1,True,False);assert new!=k and not session.chunk(k,1)
            def p95(x):return float(np.percentile(x,95)) if x else None
            out(dict(experiment='duplex_cpu_pipeline',packet_ms=packet,mode=mode,public_read_clips=24,synthetic_request_clips=len(prompts),played=played,blocked=blocked,route_counts=dict(counts_route),p95_first_partial_virtual_ms=p95(first_position),p95_asr_final_ms=p95(asr_final),p95_virtual_backlog_ms=p95(backlog),p95_end_to_first_buffer_ms=p95(post_end),mean_asr_rtf=float(np.mean(processing)),scope='actual inference plus virtual packet arrival; oracle clip end; no real-time playback, learner correctness or device stop latency'))
def pocket(work):
    import torch,inspect
    from pocket_tts import TTSModel
    from huggingface_hub import HfApi
    torch.set_num_threads(1)
    # No gated voice-cloning weights or user audio. Public non-cloning variant.
    api=HfApi(token=False);repo='kyutai/pocket-tts-without-voice-cloning';m=api.model_info(repo,files_metadata=True)
    assert license_is(m.card_data.license,'cc-by-4.0') and not m.gated
    assert 'language' in inspect.signature(TTSModel.load_model).parameters
    # Package resolves official public non-cloning model with no HF credential.
    model=TTSModel.load_model(language='english');voice=model.get_state_for_audio_prompt('alba')
    assert model.sample_rate>0
    model.generate_audio(voice,'Hello.')
    prompts=['Good job! Let us try again.','Take your time. What did you do yesterday?','Can you use the word in a sentence?','That is a good question. Let me explain the difference.']
    for mode in ('whole','stream'):
        first=[];elapsed=[];samples=0;clipped=0
        for text in prompts:
            start=time.perf_counter()
            if mode=='whole':chunks=[model.generate_audio(voice,text)]
            else:chunks=model.generate_audio_stream(voice,text)
            n=0
            for chunk in chunks:
                x=chunk.detach().cpu().numpy();assert np.isfinite(x).all()
                if n==0:first.append(time.perf_counter()-start)
                n+=x.size;clipped+=int((np.abs(x)>=1).sum())
            assert n>0;samples+=n;elapsed.append(time.perf_counter()-start)
        out(dict(experiment='pocket_tts',mode=mode,clips=len(prompts),first_p95_ms=float(np.percentile(first,95)*1000),rtf=sum(elapsed)/(samples/model.sample_rate),clipped=clipped,source_revision=m.sha,scope='official predefined voice; package resolves public model; revision metadata observed, no exact loaded weight hash claim'))
    if 'stop' in inspect.signature(model.generate_audio_stream).parameters:
        stop=threading.Event();it=model.generate_audio_stream(voice,prompts[1],stop=stop);next(it);start=time.perf_counter();stop.set();extra=sum(chunk.numel() for chunk in it)
        out(dict(experiment='pocket_tts_cancel',extra_samples_after_stop=extra,drain_ms=(time.perf_counter()-start)*1000,scope='generator cancellation only, not speaker hardware'))
    else:out(dict(experiment='pocket_tts_cancel',status='UNSUPPORTED_API'))
def voice_threads(work):
    for threads in (1,2,4):
        m=kokoro_engine(work,threads)
        t=[];duration=0
        for text in RESPONSES.values():
            start=time.perf_counter();a=m.generate(text,sid=0,speed=1.);t.append(time.perf_counter()-start);duration+=len(a.samples)/a.sample_rate
        out(dict(experiment='kokoro_threads',threads=threads,p95_ms=float(np.percentile(t,95)*1000),rtf=sum(t)/duration,clips=len(t),scope='warmed CPU only, no MOS'))
        del m
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['pipeline','pocket','threads','teacher'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.track=='pipeline':pipeline(a.work)
    elif a.track=='pocket':pocket(a.work)
    elif a.track=='threads':voice_threads(a.work)
    else:fast_teacher()
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
