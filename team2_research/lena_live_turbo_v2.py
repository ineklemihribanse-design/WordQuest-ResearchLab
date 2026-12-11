"""Matched actual CPU live cascade: cold vs reused prefix vs Knowledge bypass. Same input audio, same Pocket 2M voice, guarded complete text."""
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
    from lena_knowledge_router_v1 import Knowledge
    from lena_turbo_v1 import TASKS
    knowledge=Knowledge()
    fixtures=TASKS+[
        ('What is the plural of tooth?',r'\bteeth\b'),
        ('What is the past tense of drink?',r'\bdrank\b'),
        ('What is the comparative of good?',r'\bbetter\b'),
        ('What does fragile mean?',r'\b(?:broken|break|delicate)\b'),
        ('What is the opposite of wet?',r'\bdry\b'),
        ('Ask me about my family.',r'\?'),
        ('Ask me about my school.',r'\?'),
        ('Give an example of a future event.',r'\b(?:will|tomorrow|going to)\b')]
    def speakable(t):
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 .,!?;:'()\-]{0,239}",t)) and 1<=len(tokens(t))<=25 and bool(re.search(r'[.!?]$',t))
    prepared=[];declined=words=errors=0
    for i,(text,pattern) in enumerate(fixtures):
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
        prepared.append((i,text,pattern,recognized,max(0.,virtual-len(x)/16000)+asr_s+turn_s))
    out(dict(event='lena_live_turbo_frontend',fixtures=len(fixtures),eligible=len(prepared),endpoint_declined=declined,input_wer=errors/max(1,words)))
    if not prepared:return
    del voice_model;gc.collect()
    model=TTSModel.load_model(language='english_2m_refl_2026-10')
    voice=model.get_state_for_audio_prompt('alba');rate=model.sample_rate
    assert rate==24000
    list(model.generate_audio_stream(voice,'Hello.'))
    results={}
    def generate(recognized):
        return llm(prompt('A2',recognized,'guided'),max_tokens=40,temperature=0,grammar=grammar,stop=['<|im_end|>','<|endoftext|>'])['choices'][0]['text'].strip()
    for arm in ('cold','cached','cached_knowledge'):
        llm.reset();generate('Ask me about my day.')
        rows=[];invalid=failed=wrong_fact=0
        for i,text,pattern,recognized,front in prepared:
            start=time.perf_counter()
            if arm=='cold':llm.reset()
            # Only a synthetic finalized transcript in this experiment. This
            # is not evidence of real user confirmation or ASR certainty.
            fact=knowledge.route(recognized,final=True,confirmed=True) if arm=='cached_knowledge' else None
            if fact:
                reply=fact['reply']
                expected=knowledge.route(text,final=True,confirmed=True)
                wrong_fact+=int(not expected or (expected['family'],expected['word'],expected['fact'])!=(fact['family'],fact['word'],fact['fact']))
            else:reply=generate(recognized)
            generation=time.perf_counter()-start
            if not speakable(reply):invalid+=1;continue
            match=re.match(r'^(.{4,240}?[.!?])(?:\s+|$)',reply,re.S)
            part=match.group(1) if match else reply
            try:
                start=time.perf_counter();first=None;nonquiet=None;samples=0
                for c in model.generate_audio_stream(voice,part):
                    x=c.detach().cpu().numpy().reshape(-1);assert x.size and np.isfinite(x).all()
                    elapsed=time.perf_counter()-start
                    if first is None:first=elapsed
                    if nonquiet is None and float(np.sqrt(np.mean(x*x)))>.001:nonquiet=elapsed
                    samples+=len(x)
                assert first is not None and nonquiet is not None
                session=Session();assert session.open(i+1);key=session.speech(i+1,True,False)
                assert session.pause(key) and session.complete(key,True) and session.accept_transcript(key,recognized,True,True) and session.reply(key,reply) and session.chunk(key,0)
                new=session.speech(i+1,True,False);assert new!=key and not session.chunk(key,1)
                rows.append(dict(i=i,bypass=bool(fact),generation=generation,front=front,tts=nonquiet,combined=front+generation+nonquiet,concept=bool(re.search(pattern,reply,re.I)),first_concept=bool(re.search(pattern,part,re.I)),reply=reply))
            except (ValueError,RuntimeError,AssertionError) as e:
                failed+=1;out(dict(event='lena_live_turbo_rejection',arm=arm,fixture=i,error=type(e).__name__))
        results[arm]=rows
        pct=lambda key,rr:float(np.percentile([v[key]*1000 for v in rr],95)) if rr else None
        out(dict(experiment='lena_live_turbo_v2',arm=arm,fixtures=len(fixtures),eligible=len(prepared),success=len(rows),invalid=invalid,failed=failed,knowledge_bypass=sum(v['bypass'] for v in rows),knowledge_wrong_route=wrong_fact,concept_hits=sum(v['concept'] for v in rows),first_sentence_concept_hits=sum(v['first_concept'] for v in rows),combined_p95_ms=pct('combined',rows),generation_p95_ms=pct('generation',rows),frontend_p95_ms=pct('front',rows),tts_p95_ms=pct('tts',rows),bypass_combined_p95_ms=pct('combined',[v for v in rows if v['bypass']]),release_eligible=False,scope='24 authored synthetic requests; shared ASR/endpoint evidence, serial complete response then first nonquiet PCM; no physical playback, no actual user confirmation or semantic safety certification'))
    common=set.intersection(*[{v['i'] for v in rr} for rr in results.values()])
    for arm,rr in results.items():
        rows=[v for v in rr if v['i'] in common]
        out(dict(experiment='lena_live_turbo_v2_paired',arm=arm,paired=len(rows),combined_p95_ms=float(np.percentile([v['combined']*1000 for v in rows],95)) if rows else None,concept_hits=sum(v['concept'] for v in rows),release_eligible=False))
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
