"""VoiceLab 200 authored prompts + synthetic grammar-error preservation probe.
No human MOS, actual learner speech or user voice cloning. CPU metrics only.
"""
import argparse,pathlib,time,math
import numpy as np
from voice_real_pilot import out,license_is,tokens,distance
from duplex_pipeline import kokoro_engine,zipformer
def run(work):
    import torch
    from pocket_tts import TTSModel
    from huggingface_hub import HfApi
    from scipy.signal import resample_poly
    torch.set_num_threads(1)
    meta=HfApi(token=False).model_info('kyutai/pocket-tts-without-voice-cloning',files_metadata=True)
    assert license_is(meta.card_data.license,'cc-by-4.0') and not meta.gated
    pocket=TTSModel.load_model(language='english');voice=pocket.get_state_for_audio_prompt('alba')
    pocket.generate_audio(voice,'Hello.')
    kokoro=kokoro_engine(work,2);asr=zipformer(work)
    words=['book','apple','garden','school','journey','weather','library','friend','music','family','river','market','station','mountain','holiday','lesson','picture','coffee','window','language']
    stems=['Can you use the word {} in a sentence?','Let us practise saying {}.','What does the word {} mean?','Can you spell {} for me?','Think of an example with {}.','Try to explain {} in English.','Say the word {} more slowly.','Do you know another word related to {}?','Listen carefully to the word {}.','Great, let us review the word {} again.']
    prompts=[s.format(w) for s in stems for w in words];assert len(set(prompts))==200
    def decode(x,sr):
        g=math.gcd(sr,16000);z=resample_poly(x,16000//g,sr//g).astype('float32');s=asr.create_stream()
        for j in range(0,len(z),1280):
            s.accept_waveform(16000,z[j:j+1280])
            while asr.is_ready(s):asr.decode_stream(s)
        s.accept_waveform(16000,np.zeros(4800,dtype='float32'));s.input_finished()
        while asr.is_ready(s):asr.decode_stream(s)
        return tokens(asr.get_result(s))
    def produce(model,text):
        t=time.perf_counter();first=None;buf=[]
        if model=='pocket':
            sr=pocket.sample_rate
            for z in pocket.generate_audio_stream(voice,text):
                x=z.detach().cpu().numpy().astype('float32').reshape(-1)
                if first is None:first=time.perf_counter()-t
                buf.append(x)
        else:
            a=kokoro.generate(text,sid=0,speed=1.);first=time.perf_counter()-t;sr=a.sample_rate;buf=[np.asarray(a.samples,dtype='float32')]
        x=np.concatenate(buf);assert len(x)>0 and np.isfinite(x).all()
        return x,sr,first,time.perf_counter()-t
    for model in ('pocket','kokoro'):
        first=[];elapsed=[];seconds=0;errors=total=clip=empty=0
        for text in prompts:
            x,sr,t,e=produce(model,text);first.append(t);elapsed.append(e);seconds+=len(x)/sr;clip+=int((np.abs(x)>=1).sum())
            ref=tokens(text);hyp=decode(x,sr);total+=len(ref);errors+=distance(ref,hyp);empty+=not hyp
        out(dict(experiment='voice_v3_200_prompt_proxy',model=model,clips=len(prompts),first_buffer_p95_ms=float(np.percentile(first,95)*1000),rtf=sum(elapsed)/seconds,asr_prompt_deviation=errors/total,empty=empty,clipped_samples=clip,audio_seconds=seconds,scope='ASR intelligibility proxy only; not human MOS, prosody or actual listening quality; Kokoro synchronous versus Pocket first chunk'))
    pairs=[('He go to school.','He goes to school.'),('She have a book.','She has a book.'),('They is ready.','They are ready.'),('I goed there.','I went there.'),('She can sings.','She can sing.'),('He do not know.','He does not know.'),('I saw two cat.','I saw two cats.'),('She enjoy read books.','She enjoys reading books.'),('I am interested on music.','I am interested in music.'),('Do she like coffee?','Does she like coffee?')]
    for model in ('pocket','kokoro'):
        exact=corrected=other=control_exact=0
        for bad,good in pairs:
            x,sr,*_=produce(model,bad);hyp=decode(x,sr)
            if hyp==tokens(bad):exact+=1
            elif hyp==tokens(good):corrected+=1
            else:other+=1
            x,sr,*_=produce(model,good);control_exact+=decode(x,sr)==tokens(good)
        out(dict(experiment='synthetic_asr_grammar_preservation',tts=model,pairs=len(pairs),exact_erroneous_prompt=exact,normalized_to_correct_prompt=corrected,other=other,correct_control_exact=control_exact,scope='TTS may normalize before ASR; cannot attribute changes to ASR alone or claim learner error retention'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
