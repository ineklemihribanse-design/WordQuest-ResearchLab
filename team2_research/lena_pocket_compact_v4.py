"""V3 VoiceLab: same 200 authored prompts, actual TTS + ASR intelligibility proxy.
No human MOS, teacher judgement, voice cloning, or Android performance claim.
"""
import argparse,collections,math,pathlib,time,resource,hashlib
import numpy as np
from voice_real_pilot import out,tokens,distance,license_is
from duplex_pipeline import zipformer,kokoro_engine
WORDS=['book','window','garden','school','market','train','station','museum','river','ocean','mountain','city','library','coffee','tea','bread','music','family','friend','language']
TEMPLATES=[
'Can you tell me something about the {w}?',
'Let us use the word {w} in a sentence.',
'What do you think of the {w}?',
'Please say the word {w} one more time.',
'I learned the word {w} yesterday.',
'The next word in our exercise is {w}.',
'Good work! Now try the word {w}.',
'Could you give an example with {w}?',
'Listen carefully to the word {w}.',
'How would you describe the {w}?']
def run(work,track):
    from scipy.signal import resample_poly
    prompts=[(i,t.format(w=w)) for i,t in enumerate(TEMPLATES) for w in WORDS]
    assert len(prompts)==200 and len(set(t for _,t in prompts))==200
    asr=zipformer(work)
    if track!='kokoro':
        import torch
        from pocket_tts import TTSModel
        from huggingface_hub import HfApi
        torch.set_num_threads(1);m=HfApi(token=False).model_info('kyutai/pocket-tts-without-voice-cloning',files_metadata=True)
        assert license_is(m.card_data.license,'cc-by-4.0') and not m.gated
        assert not m.private and m.sha
        out(dict(event='pocket_source',language=track,ungated_repo=m.id,metadata_revision=m.sha,license=str(m.card_data.license),scope='runtime resolves shipped configs; exact downloaded weights logged below'))
        start_load=time.perf_counter()
        engine=TTSModel.load_model(language=track);voice=engine.get_state_for_audio_prompt('alba');sr=engine.sample_rate
        out(dict(event='pocket_load',language=track,seconds=time.perf_counter()-start_load,model_parameters=sum(p.numel() for p in engine.parameters()),sample_rate=sr))
        def generate(t):
            for c in engine.generate_audio_stream(voice,t):yield c.detach().cpu().numpy().reshape(-1)
    else:
        engine=kokoro_engine(work,2);sr=24000
        def generate(t):
            a=engine.generate(t,sid=0,speed=1.);assert a.sample_rate==sr;yield np.asarray(a.samples,dtype='float32')
    list(generate('Hello.'))
    chunk_counts=[];errors_gen=0
    stats=collections.defaultdict(list);first=[];total=[];samples=0;errors=words=clipped=empty=0
    for i,(group,t) in enumerate(prompts):
        start=time.perf_counter();chunks=[];initial=None
        try:
            for x in generate(t):
                x=np.asarray(x,dtype='float32');assert x.size and np.isfinite(x).all()
                if initial is None:initial=time.perf_counter()-start
                chunks.append(x)
            assert initial is not None
        except Exception as exc:
            errors_gen+=1;words+=len(tokens(t));errors+=len(tokens(t));empty+=1
            out(dict(event='generation_failed',index=i,error_type=type(exc).__name__))
            continue
        elapsed=time.perf_counter()-start;audio=np.concatenate(chunks);chunk_counts.append(len(chunks))
        first.append(initial);total.append(elapsed);samples+=len(audio);clipped+=int((np.abs(audio)>=1.).sum())
        g=math.gcd(sr,16000);x=resample_poly(audio,16000//g,sr//g).astype('float32')
        stream=asr.create_stream()
        for j in range(0,len(x),1280):
            stream.accept_waveform(16000,x[j:j+1280])
            while asr.is_ready(stream):asr.decode_stream(stream)
        stream.accept_waveform(16000,np.zeros(4800,dtype='float32'));stream.input_finished()
        while asr.is_ready(stream):asr.decode_stream(stream)
        hyp=tokens(asr.get_result(stream));ref=tokens(t);e=distance(ref,hyp);errors+=e;words+=len(ref);empty+=not hyp
        stats[group].append((e,len(ref),initial,elapsed,len(audio)))
        if (i+1)%50==0:out(dict(event='v3_voice_progress',model=track,completed=i+1))
    assert first,'all generation failed'
    def p95(v):return float(np.percentile(v,95)*1000)
    out(dict(experiment='pocket_compact_v4',model=track,clips=len(prompts),generated=len(first),generation_failures=errors_gen,median_chunks=float(np.median(chunk_counts)),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,reference_words=words,errors=errors,asr_wer_proxy=errors/words,first_chunk_p95_ms=p95(first),total_p95_ms=p95(total),rtf=sum(total)/(samples/sr),empty_asr=empty,clipped_samples=clipped,per_prompt_family={str(k):dict(clips=len(v),asr_wer_proxy=sum(r[0] for r in v)/sum(r[1] for r in v),first_chunk_p95_ms=p95([r[2] for r in v])) for k,v in stats.items()},scope='same authored prompts, different preset voice identities and one CPU thread Pocket vs two Kokoro; ASR errors confound intelligibility; not MOS or accent quality'))
    cache=pathlib.Path(__import__('os').environ.get('HF_HOME',str(pathlib.Path.home()/'.cache/huggingface')))/'hub'
    # Record actual cached public model weight blobs (aggregate, no voice data).
    for folder in sorted(cache.glob('models--kyutai--pocket-tts*/snapshots/*')):
        for p in sorted(folder.rglob('*.safetensors')):
            with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
            out(dict(event='pocket_cached_weight',snapshot=folder.name,file=p.relative_to(folder).as_posix(),bytes=p.stat().st_size,sha256=h))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['kokoro','english_2026-10','english_2026-10_wer_rl','english_18m_2026-10','english_18m_refl_2026-10','english_7m_2026-10','english_7m_refl_2026-10','english_2m_2026-10','english_2m_refl_2026-10'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work,a.track)
