"""Integrated CPU cascade: real streaming ASR, Smart Turn, Qwen GGUF, Pocket TTS.
Authored synthetic requests and known clip end; not actual physical duplex or learner gold.
"""
import argparse,pathlib,time,re,collections,threading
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
    from pocket_tts import TTSModel
    from llama_cpp import Llama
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
    pm=api.model_info('kyutai/pocket-tts-without-voice-cloning',files_metadata=True)
    assert license_is(pm.card_data.license,'cc-by-4.0') and not pm.gated
    voice_model=TTSModel.load_model(language='english');voice=voice_model.get_state_for_audio_prompt('alba')
    assert voice_model.sample_rate>0
    voice_model.generate_audio(voice,'Hello.')
    fixtures=[('A1','What does the word book mean?'),('A2','Can you speak more slowly?'),('A1','Ask me about my day.'),('B1','Give me an example of past tense.'),('A2','Could you give me a hint?'),('B2','Explain a conditional sentence.'),('A1','How do you spell apple?'),('B1','What is a synonym for happy?'),('A2','Let us change the topic.'),('B2','Can you explain this more simply?'),('A2','I went to the park yesterday.'),('B1','Let us practise ordering food.')]
    lat=[];n_decline=0;words=errors=0;short=0;counts=collections.Counter();extra=[]
    for i,(level,text) in enumerate(fixtures):
        # Only predefined voice, no real speaker cloning.
        y=voice_model.generate_audio(voice,text).detach().cpu().numpy().astype('float32')
        g=__import__('math').gcd(voice_model.sample_rate,16000);x=resample_poly(y,16000//g,voice_model.sample_rate//g).astype('float32')
        s=Session();assert s.open(i+1);k=s.speech(i+1,True,False);stream=asr.create_stream();virtual=0.
        for j in range(0,len(x),1280):
            arrival=min(j+1280,len(x))/16000;t=time.perf_counter();stream.accept_waveform(16000,x[j:j+1280])
            while asr.is_ready(stream):asr.decode_stream(stream)
            virtual=max(virtual,arrival)+time.perf_counter()-t
        t=time.perf_counter()
        stream.accept_waveform(16000,np.zeros(4800,dtype='float32'));stream.input_finished()
        while asr.is_ready(stream):asr.decode_stream(stream)
        recognized=asr.get_result(stream);asr_s=time.perf_counter()-t
        ref=tokens(text);hyp=tokens(recognized);words+=len(ref);errors+=distance(ref,hyp)
        assert s.pause(k)
        t=time.perf_counter();p=extract(x,feature,sessions);turn_s=time.perf_counter()-t
        accepted=bool(min(p[:2])>=.5)
        # No forced turn completion or speech playback on disagreement.
        if not accepted or not recognized.strip():n_decline+=1;continue
        assert s.complete(k,True) and s.accept_transcript(k,recognized,True,True)
        # Finalized machine text is NOT verified pedagogical evidence. No grammar correction.
        prompt=f'<|im_start|>system\nYou are a friendly English tutor for CEFR {level}. Answer in at most 20 words. Do not diagnose or correct the student. Ask a short clarification if needed.<|im_end|>\n<|im_start|>user\n{recognized}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        t=time.perf_counter();parts=[];first=None
        for item in llm(prompt,max_tokens=96,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
            z=item['choices'][0]['text'];parts.append(z)
            if first is None and z.strip():first=time.perf_counter()-t
        response=''.join(parts).strip();llm_s=time.perf_counter()-t
        if not response or '<think>' in response or '</think>' in response:n_decline+=1;continue
        short+=len(tokens(response))<=20
        # Buffer only the completed response; never call this a speculative streaming LLM.
        assert s.reply(k,response)
        stop=threading.Event()
        import inspect
        kwargs={'stop':stop} if 'stop' in inspect.signature(voice_model.generate_audio_stream).parameters else {}
        t=time.perf_counter();it=voice_model.generate_audio_stream(voice,response,**kwargs);chunk=next(it);tts_s=time.perf_counter()-t
        assert chunk.numel()>0 and np.isfinite(chunk.detach().cpu().numpy()).all() and s.chunk(k,0)
        backlog=max(0.,virtual-len(x)/16000)
        lat.append((asr_s,turn_s,first or llm_s,llm_s,tts_s,backlog+asr_s+turn_s+llm_s+tts_s))
        new=s.speech(i+1,True,False);assert new!=k and not s.chunk(k,1)
        if kwargs:
            stop.set();extra.append(sum(v.numel() for v in it))
        else:it.close()
    assert words and len(lat)>0
    labels=['asr_final','turn_inference','llm_first_text','llm_full_response','tts_first_chunk','virtual_end_to_first_buffer']
    result={k+'_p95_ms':float(np.percentile([r[i] for r in lat],95)*1000) for i,k in enumerate(labels)}
    out(dict(experiment='duplex_v6_q8_integrated',fixtures=len(fixtures),accepted=len(lat),declined=n_decline,synthetic_request_reference_wer=errors/words,short_responses=short,cancelled_old_chunks=len(lat),extra_generated_samples_max=max(extra) if extra else None,**result,scope='actual frozen model inference on authored TTS requests; known clip boundary, no hardware, no teacher quality or independent L2 evaluation',release_eligible=False))
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
