"""Matched serial versus overlapping Kokoro first sentence synthesis, with full-response commit barrier."""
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
    from duplex_pipeline import kokoro_engine
    from concurrent.futures import ThreadPoolExecutor
    voice_model=kokoro_engine(work,1)
    def synth(text):
        audio=voice_model.generate(text,sid=6,speed=1.)
        x=np.asarray(audio.samples,dtype='float32')
        assert audio.sample_rate==24000 and len(x)>100 and np.isfinite(x).all()
        return x
    fixtures=[('A1','What does the word book mean?'),('A2','Can you speak more slowly?'),('A1','Ask me about my day.'),('B1','Give me an example of past tense.'),('A2','Could you give me a hint?'),('B2','Explain a conditional sentence.'),('A1','How do you spell apple?'),('B1','What is a synonym for happy?'),('A2','Let us change the topic.'),('B2','Can you explain this more simply?'),('A2','I went to the park yesterday.'),('B1','Let us practise ordering food.')]
    rows={'serial':[],'overlap':[]};declined=0;words=errors=0
    rejects=collections.Counter()
    def speakable(text):
        return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .,!?;:'\"()\-]*",text.strip())) and bool(re.search(r'[A-Za-z]',text)) and len(text)<=240 and 1<=len(tokens(text))<=25

    # Reuse identical recognized utterance and endpoint evidence across both arms.
    # Speculative audio is never played: commit after complete text passes checks.
    with ThreadPoolExecutor(max_workers=1) as pool:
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
            prompt=f'<|im_start|>system\nYou are a patient English tutor for CEFR {level}. Give two short sentences, at most 25 words. Ask a simple follow-up question. Do not diagnose or correct the learner.<|im_end|>\n<|im_start|>user\n{recognized}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            for mode in (('serial','overlap') if i%2==0 else ('overlap','serial')):
                llm.reset();start=time.perf_counter();buf='';future=None;first_sentence=None;first_text=None
                def prepare(text):
                    y=synth(text);return y,time.perf_counter()
                for item in llm(prompt,max_tokens=80,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
                    z=item['choices'][0]['text'];buf+=z
                    if first_text is None and z.strip():first_text=time.perf_counter()-start
                    # Only complete bounded sentences; abbreviations can still be ambiguous.
                    match=re.match(r'^(.{4,240}?[.!?])\s+',buf.strip(),re.S)
                    if mode=='overlap' and future is None and match and speakable(match.group(1)):
                        first_sentence=match.group(1);future=pool.submit(prepare,first_sentence)
                text_out=buf.strip();done=time.perf_counter()
                if not speakable(text_out):
                    rejects[mode+'_invalid_text']+=1
                    if future is not None:
                        try:future.result()
                        except Exception:rejects[mode+'_discarded_synth_error']+=1
                    continue
                # Both arms synthesize exactly the same first sentence when possible.
                match=re.match(r'^(.{4,240}?[.!?])(?:\s+|$)',text_out,re.S)
                part=match.group(1) if match else text_out
                if future is None:future=pool.submit(prepare,part)
                elif part!=first_sentence:
                    future.result();future=pool.submit(prepare,part)
                try:pcm,ready=future.result()
                except Exception:
                    rejects[mode+'_synth_error']+=1;continue
                session=Session();assert session.open(i+1);key=session.speech(i+1,True,False)
                assert session.pause(key) and session.complete(key,True) and session.accept_transcript(key,recognized,True,True)
                assert session.reply(key,text_out) and session.chunk(key,0)
                commit=max(ready,done)-start
                base=max(0.,virtual-len(x)/16000)+asr_s+turn_s
                rows[mode].append(dict(fixture=i,reply=text_out,first=first_text or 0,full=done-start,buffer_ready=ready-start,commit=commit,combined=base+commit,samples=len(pcm)))
                new=session.speech(i+1,True,False);assert new!=key and not session.chunk(key,1)
    assert words
    matched=sorted(set(v['fixture'] for v in rows['serial'])&set(v['fixture'] for v in rows['overlap']))
    out(dict(event='lena_overlap_rejections',fixtures=len(fixtures),endpoint_declined=declined,rejections=dict(rejects),valid_serial=len(rows['serial']),valid_overlap=len(rows['overlap']),paired=len(matched),release_eligible=False))
    if not matched:
        out(dict(status='NO_VALID_PAIRS',release_eligible=False));return
    a={v['fixture']:v for v in rows['serial']};b={v['fixture']:v for v in rows['overlap']}
    same=[i for i in matched if a[i]['reply']==b[i]['reply']]
    if not same:
        out(dict(status='NO_IDENTICAL_PAIRS',release_eligible=False));return
    for mode,rs in [('serial',a),('overlap',b)]:
        chosen=[rs[i] for i in same]
        metrics={k+'_p95_ms':float(np.percentile([v[k]*1000 for v in chosen],95)) for k in ('first','full','buffer_ready','commit','combined')}
        out(dict(experiment='lena_kokoro_overlap',mode=mode,fixtures=len(fixtures),paired_identical=len(same),paired_accepted=len(matched),endpoint_declined=declined,synthetic_request_wer=errors/words,**metrics,release_eligible=False,scope='actual CPU ASR/Smart Turn/Qwen/Kokoro inference, known clip boundary, speculative synthesis only; no speaker playback, no human teaching grade'))
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
