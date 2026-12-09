"""V3 real model chain on authored synthetic requests: streaming ASR, Smart Turn,
Qwen GGUF, Pocket TTS. Candidate end is supplied by fixture, not detected live.
No grammar correction or product activation. No human quality/device claims.
"""
import argparse,pathlib,time,collections
import numpy as np
from voice_real_pilot import out,license_is,tokens,distance
from streaming_zipformer_queue import verify_file
from duplex_pipeline import zipformer
from live_policy_regression import Session
def run(work):
    import torch,onnxruntime as ort
    from pocket_tts import TTSModel
    from huggingface_hub import HfApi
    from llama_cpp import Llama
    from transformers import WhisperFeatureExtractor
    from scipy.signal import resample_poly
    from endpoint_voice_pilot import verified_file
    from turn_train_head import extract
    torch.set_num_threads(1)
    api=HfApi(token=False);repo='kyutai/pocket-tts-without-voice-cloning';meta=api.model_info(repo,files_metadata=True)
    assert license_is(meta.card_data.license,'cc-by-4.0') and not meta.gated
    tts=TTSModel.load_model(language='english');voice=tts.get_state_for_audio_prompt('alba')
    tts.generate_audio(voice,'Hello.')
    from math import gcd
    asr=zipformer(work)
    smartrepo='pipecat-ai/smart-turn-v3';sm=api.model_info(smartrepo,revision='f766f81d3cfdf7737ac64aad813d91bbfd56bf93',files_metadata=True)
    assert license_is(sm.card_data.license,'bsd-2-clause')
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    sessions=[]
    for name in ('smart-turn-v3.1-cpu.onnx','smart-turn-v3.2-cpu.onnx'):
        p,_=verified_file(smartrepo,sm,name,work);sessions.append(ort.InferenceSession(p,sess_options=opt,providers=['CPUExecutionProvider']))
    extractor=WhisperFeatureExtractor(chunk_length=8)
    origin=api.model_info('Qwen/Qwen3-0.6B',revision='c1899de289a04d12100db370d81485cdf75e47ca',files_metadata=True)
    assert license_is(origin.card_data.license,'apache-2.0')
    repo='ggml-org/Qwen3-0.6B-GGUF';m=api.model_info(repo,revision='afe8ad3577aa22500b3cd1c880f153b3b0e1cae8',files_metadata=True)
    names=[s.rfilename for s in m.siblings if s.rfilename.endswith('-Q4_0.gguf')];assert len(names)==1
    path=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(path),n_ctx=1024,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    fixtures=[('A1','What is a book?'),('A1','Ask me about my family.'),('A2','Give me a hint about the word travel.'),('A2','Can you speak more slowly?'),('B1','Give one example of the past tense.'),('B1','What does interested mean?'),('B2','Give an example of a conditional.'),('B2','How can I practice listening?'),('A1','Can you ask another question?'),('A2','I like to read books.'),('B1','Tell me about a new word.'),('B2','What is a polite way to ask for help?')]
    # Warm model on unrelated authored text.
    list(llm('Hello',max_tokens=2,stream=True,temperature=0))
    report=[];errors=words=0;wait=empty=unsafe=cancelled=0
    for i,(level,text) in enumerate(fixtures):
        audio=tts.generate_audio(voice,text).detach().cpu().numpy().reshape(-1)
        g=gcd(tts.sample_rate,16000);x=resample_poly(audio,16000//g,tts.sample_rate//g).astype('float32')
        assert np.isfinite(x).all()
        session=Session();assert session.open(i+1);key=session.speech(i+1,True,False)
        stream=asr.create_stream();virtual=0.;packet=1280
        for j in range(0,len(x),packet):
            start=time.perf_counter();stream.accept_waveform(16000,x[j:j+packet])
            while asr.is_ready(stream):asr.decode_stream(stream)
            virtual=max(virtual,min(j+packet,len(x))/16000)+time.perf_counter()-start
        end=len(x)/16000;start=time.perf_counter()
        # Silence is fixture-provided; endpoint score is computed on actual audio.
        padded=np.pad(x,(0,4800));p=extract(padded,extractor,sessions);endpoint=time.perf_counter()-start
        if min(p[:2])<.5:wait+=1;continue
        assert session.pause(key) and session.complete(key,True)
        start=time.perf_counter();stream.accept_waveform(16000,np.zeros(4800,dtype='float32'));stream.input_finished()
        while asr.is_ready(stream):asr.decode_stream(stream)
        hyp=asr.get_result(stream);final=time.perf_counter()-start
        ref=tokens(text);errors+=distance(ref,tokens(hyp));words+=len(ref)
        if not hyp.strip():empty+=1;continue
        # Final fixture text is not independently verified: only allow generic
        # response research, no diagnosis or learning event.
        assert session.accept_transcript(key,hyp,True,True)
        prompt=f'<|im_start|>system\nYou are an English tutor for CEFR {level}. Answer in one short sentence. Do not diagnose or correct the learner. Give a helpful example or ask one question.<|im_end|>\n<|im_start|>user\n{hyp}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        start=time.perf_counter();first=None;parts=[]
        for r in llm(prompt,max_tokens=32,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
            chunk=r['choices'][0]['text']
            if first is None and chunk.strip():first=time.perf_counter()-start
            parts.append(chunk)
        reply=''.join(parts).strip();generation=time.perf_counter()-start
        if not reply or '<think>' in reply or '</think>' in reply or len(tokens(reply))>28:unsafe+=1;continue
        # Only a research buffer. No audio played or correction approved.
        assert session.reply(key,reply)
        start=time.perf_counter();it=tts.generate_audio_stream(voice,reply);chunk=next(it);first_audio=time.perf_counter()-start
        assert chunk.numel()>0 and np.isfinite(chunk.detach().cpu().numpy()).all()
        assert session.chunk(key,0);new=session.speech(i+1,True,False);assert new!=key and not session.chunk(key,1)
        if hasattr(it,'close'):it.close()
        cancelled+=1
        report.append(dict(endpoint_ms=endpoint*1000,final_ms=final*1000,first_text_ms=first*1000 if first is not None else None,full_text_ms=generation*1000,first_audio_ms=first_audio*1000,total_ms=300+max(0,virtual-end)*1000+(endpoint+final+generation+first_audio)*1000))
    def p95(k):
        values=[r[k] for r in report if r[k] is not None];return float(np.percentile(values,95)) if values else None
    out(dict(experiment='v3_actual_model_chain',fixtures=len(fixtures),completed=len(report),endpoint_wait=wait,empty=empty,format_blocked=unsafe,stale_chunk_rejected=cancelled,synthetic_prompt_wer=errors/words if words else None,**{k+'_p95':p95(k) for k in ('endpoint_ms','final_ms','first_text_ms','full_text_ms','first_audio_ms','total_ms')},scope='synthetic requests, virtual input arrival and supplied candidate end; full text before TTS, no real playback, no pedagogical scoring; blocked replies excluded from timing'))
    assert report,'no completed chain'
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
