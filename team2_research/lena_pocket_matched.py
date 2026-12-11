"""Matched full ASR/SmartTurn/guided Qwen frontend with Kokoro and Pocket 7M/2M streaming backends."""
import argparse,pathlib,time,re,collections,gc
import numpy as np
from voice_real_pilot import out,license_is,tokens,distance
from streaming_zipformer_queue import verify_file
from duplex_pipeline import zipformer
from live_policy_regression import Session
from turn_train_head import extract
from endpoint_voice_pilot import verified_file
def run(work):
    import torch,onnxruntime as ort
    from huggingface_hub import HfApi
    from transformers import WhisperFeatureExtractor
    from llama_cpp import Llama,LlamaGrammar
    from scipy.signal import resample_poly
    api=HfApi(token=False);torch.set_num_threads(1)
    asr=zipformer(work)
    meta=api.model_info('pipecat-ai/smart-turn-v3',revision='f766f81d3cfdf7737ac64aad813d91bbfd56bf93',files_metadata=True)
    assert license_is(meta.card_data.license,'bsd-2-clause')
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    sessions=[]
    for n in ('smart-turn-v3.1-cpu.onnx','smart-turn-v3.2-cpu.onnx'):
        p,_=verified_file('pipecat-ai/smart-turn-v3',meta,n,work);sessions.append(ort.InferenceSession(p,sess_options=opt,providers=['CPUExecutionProvider']))
    feature=WhisperFeatureExtractor(chunk_length=8)
    origin=api.model_info('Qwen/Qwen3-0.6B',files_metadata=True);assert license_is(origin.card_data.license,'apache-2.0')
    repo='ggml-org/Qwen3-0.6B-GGUF';m=api.model_info(repo,revision='afe8ad3577aa22500b3cd1c880f153b3b0e1cae8',files_metadata=True)
    names=[s.rfilename for s in m.siblings if s.rfilename.endswith('-Q8_0.gguf')];assert len(names)==1
    path=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(path),n_ctx=1024,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    from duplex_pipeline import kokoro_engine
    from pocket_tts import TTSModel
    from lena_cefr_model_compare import prompt
    voice_model=kokoro_engine(work,1)
    def synth(text):
        a=voice_model.generate(text,sid=6,speed=1.)
        x=np.asarray(a.samples,dtype='float32')
        assert a.sample_rate==24000 and len(x)>100 and np.isfinite(x).all()
        return x
    grammar=LlamaGrammar.from_string('root ::= [A-Za-z] tail{0,239}\ntail ::= [A-Za-z0-9 .,!?;:()] | "-" | "\x27"',verbose=False)
    fixtures=[('A1','What does enormous mean?'),('A2','What is the opposite of hot?'),('A1','Ask me about my day.'),('B1','What is the past tense of go?'),('A2','What does purchase mean?'),('B2','Explain a conditional sentence.'),('A1','How do you spell apple?'),('B1','What is the opposite of happy?'),('A2','What is the plural of child?'),('B2','Can you explain this more simply?'),('A2','I went to the park yesterday.'),('B1','Let us practise ordering food.')]
    def speakable(t):
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 .,!?;:'()\-]{0,239}",t)) and 1<=len(tokens(t))<=25 and bool(re.search(r'[.!?]$',t))
    prepared=[];declined=invalid=words=errors=0
    for i,(level,text) in enumerate(fixtures):
        x=resample_poly(synth(text),2,3).astype('float32')
        stream=asr.create_stream();virtual=0.
        for j in range(0,len(x),320):
            arrival=min(j+320,len(x))/16000;t=time.perf_counter();stream.accept_waveform(16000,x[j:j+320])
            while asr.is_ready(stream):asr.decode_stream(stream)
            virtual=max(virtual,arrival)+time.perf_counter()-t
        t=time.perf_counter();stream.accept_waveform(16000,np.zeros(4800,dtype='float32'));stream.input_finished()
        while asr.is_ready(stream):asr.decode_stream(stream)
        recognized=asr.get_result(stream);asr_s=time.perf_counter()-t
        ref=tokens(text);words+=len(ref);errors+=distance(ref,tokens(recognized))
        t=time.perf_counter();p=extract(x,feature,sessions);turn_s=time.perf_counter()-t
        if min(p[:2])<.5 or not recognized.strip() or '<|' in recognized or '|>' in recognized:
            declined+=1;continue
        llm.reset();start=time.perf_counter()
        reply=llm(prompt(level,recognized,'guided'),max_tokens=80,temperature=0,grammar=grammar,stop=['<|im_end|>','<|endoftext|>'])['choices'][0]['text'].strip()
        generation=time.perf_counter()-start
        if not speakable(reply):invalid+=1;continue
        match=re.match(r'^(.{4,240}?[.!?])(?:\s+|$)',reply,re.S)
        part=match.group(1) if match else reply
        prepared.append((i,recognized,reply,part,max(0.,virtual-len(x)/16000)+asr_s+turn_s+generation))
    llm.close();del llm;gc.collect()
    out(dict(event='pocket_matched_frontend',fixtures=len(fixtures),accepted=len(prepared),endpoint_declined=declined,invalid_reply=invalid,synthetic_input_wer=errors/max(1,words),release_eligible=False))
    if not prepared:return
    # Same completed guarded text and same measured frontend latency for all arms.
    for name in ('kokoro','english_7m_refl_2026-10','english_2m_refl_2026-10'):
        model=None;voice=None
        if name=='kokoro':
            def chunks(t):yield synth(t)
            rate=24000
        else:
            model=TTSModel.load_model(language=name);voice=model.get_state_for_audio_prompt('alba');rate=model.sample_rate
            def chunks(t):
                for c in model.generate_audio_stream(voice,t):yield c.detach().cpu().numpy().reshape(-1)
        assert isinstance(rate,int) and 8000<=rate<=48000
        list(chunks('Hello.'))
        rows=[];failed=0
        for i,recognized,reply,part,front in prepared:
            try:
                start=time.perf_counter();first=None;nonquiet=None;total_samples=0
                for c in chunks(part):
                    x=np.asarray(c,dtype=np.float32);assert x.size and np.isfinite(x).all()
                    elapsed=time.perf_counter()-start
                    if first is None:first=elapsed
                    if nonquiet is None and float(np.sqrt(np.mean(x*x)))>.001:nonquiet=elapsed
                    total_samples+=len(x)
                full=time.perf_counter()-start
                assert first is not None and nonquiet is not None and total_samples>0
                s=Session();assert s.open(i+1);key=s.speech(i+1,True,False)
                assert s.pause(key) and s.complete(key,True) and s.accept_transcript(key,recognized,True,True) and s.reply(key,reply) and s.chunk(key,0)
                new=s.speech(i+1,True,False);assert new!=key and not s.chunk(key,1)
                rows.append(dict(fixture=i,first=first,nonquiet=nonquiet,full=full,combined=front+nonquiet,samples=total_samples,rtf=full/(total_samples/rate)))
            except (ValueError,RuntimeError,AssertionError) as e:
                failed+=1;out(dict(event='pocket_backend_rejection',model=name,fixture=i,error_type=type(e).__name__))
        if rows:
            out(dict(experiment='lena_pocket_matched',model=name,fixtures=len(fixtures),eligible=len(prepared),success=len(rows),failed=failed,sample_rate=rate,**{k+'_p95_ms':float(np.percentile([v[k]*1000 for v in rows],95)) for k in ('first','nonquiet','full','combined')},median_rtf=float(np.median([v['rtf'] for v in rows])),release_eligible=False,scope='fixed shared actual CPU frontend, post-commit TTS, nonquiet PCM readiness proxy; not real-time speaker latency; different voices; rejected fixtures counted'))
        else:out(dict(experiment='lena_pocket_matched',model=name,success=0,failed=failed,release_eligible=False))
        if model is not None:del model,voice;gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
