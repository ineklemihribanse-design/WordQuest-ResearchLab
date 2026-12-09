"""Remaining CPU model comparisons. Public LibriSpeech development only.
No private recordings or weights exported. Noise is simulated; not device or learner gold.
"""
import argparse,pathlib,time,hashlib,math,collections,json
import numpy as np
from voice_real_pilot import out,tokens,distance
from model_upgrade_queue import cohort
def moonshine(work,size):
    from moonshine_voice import Transcriber,TranscriptEventListener
    from moonshine_voice.moonshine_api import ModelArch
    from moonshine_voice.download import find_model_info,download_model_from_info
    arch=getattr(ModelArch,size.upper()+'_STREAMING')
    info=find_model_info('en',arch)
    path,resolved=download_model_from_info(info,cache_root=work/'models')
    assert resolved==arch
    inventory={}
    for p in sorted(pathlib.Path(path).rglob('*')):
        if p.is_file():
            h=hashlib.sha256()
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
            inventory[str(p.relative_to(path))]=h.hexdigest()
    out(dict(event='moonshine_model_inventory',arch=size,files=len(inventory),sha256_inventory=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest(),scope='observed hashes; publisher downloader checks dependencies'))
    m=Transcriber(model_path=path,model_arch=resolved)
    rows=cohort(work)
    for packet in (80,160):
        errors=words=empty=changes=0;lat=[];first=[];audio_s=0
        for x,ref in rows:
            final=[];partials=[];pos=0
            class Listener(TranscriptEventListener):
                def on_line_text_changed(self,event):
                    if event.line.text.strip():partials.append((pos,event.line.text))
                def on_line_completed(self,event):final.append(event.line.text)
            stream=m.create_stream(update_interval=.2);listener=Listener();stream.add_listener(listener);stream.start()
            start=time.perf_counter()
            for i in range(0,len(x),packet*16):
                chunk=x[i:i+packet*16];pos=min(i+len(chunk),len(x))/16
                stream.add_audio(chunk.tolist(),16000)
            stream.stop();elapsed=time.perf_counter()-start;stream.close()
            hyp=tokens(' '.join(final));errors+=distance(ref,hyp);words+=len(ref);empty+=not hyp
            changes+=len(partials);lat.append(elapsed);audio_s+=len(x)/16000
            if partials:first.append(partials[0][0])
        out(dict(experiment='moonshine_v2_streaming',arch=size,packet_ms=packet,records=len(rows),wer=errors/words,empty=empty,rtf=sum(lat)/audio_s,p95_compute_ms=float(np.percentile(lat,95)*1000),first_partial_audio_position_p95_ms=float(np.percentile(first,95)) if first else None,partial_count=len(first),partial_updates=changes,scope='virtual audio delivery; native read development; not device wall clock'))
    m.close()
def denoise(work,kind):
    from scipy.signal import resample_poly
    from duplex_pipeline import zipformer
    rows=cohort(work)[:64];asr=zipformer(work)
    if kind=='rnnoise':
        from pyrnnoise import RNNoise
        def enhance(x):
            z=np.clip(x*32768,-32768,32767).astype('int16')[None,:];m=RNNoise(sample_rate=48000)
            frames=[np.asarray(f).reshape(-1) for _,f in m.denoise_chunk(z,partial=True)]
            return np.concatenate(frames).astype('float32')/32768
    else:
        import torch
        from df.enhance import init_df,enhance as df_enhance
        torch.set_num_threads(1)
        model,state,_=init_df()
        assert state.sr()==48000
        def enhance(x):
            return df_enhance(model,state,torch.from_numpy(x[None,:]),pad=True).detach().cpu().numpy().reshape(-1)
    def recognize(x):
        s=asr.create_stream()
        for j in range(0,len(x),1280):
            s.accept_waveform(16000,x[j:j+1280].astype('float32'))
            while asr.is_ready(s):asr.decode_stream(s)
        s.accept_waveform(16000,np.zeros(4800,dtype='float32'));s.input_finished()
        while asr.is_ready(s):asr.decode_stream(s)
        return tokens(asr.get_result(s))
    for snr in (0,10):
        agg=collections.defaultdict(lambda:dict(errors=0,words=0,noise_mse=[],seconds=0.,compute=0.))
        for i,(x,ref) in enumerate(rows):
            x=resample_poly(x,3,1).astype('float32');n=np.random.default_rng(762+i).normal(size=len(x)).astype('float32')
            noisy=x+n*np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-12))/10**(snr/20)
            scale=max(1.,float(np.abs(noisy).max())/.98);x/=scale;noisy/=scale
            start=time.perf_counter();y=enhance(noisy);elapsed=time.perf_counter()-start
            assert np.isfinite(y).all() and len(y)>0
            # Do not estimate a favorable alignment from the dev reference.
            # Fixed zero-offset waveform error is a proxy, not perceptual quality.
            y=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]
            for label,z,secs in [('raw',noisy,0.),(kind,y,elapsed)]:
                r=agg[label];r['errors']+=distance(ref,recognize(resample_poly(z,1,3)));r['words']+=len(ref)
                r['noise_mse'].append(float(np.mean((z-x)**2)));r['seconds']+=len(x)/48000;r['compute']+=secs
        for name,r in agg.items():
            out(dict(experiment='denoise_asr_comparison',model=name,backend=kind,snr_db=snr,records=len(rows),wer=r['errors']/r['words'],rtf=r['compute']/r['seconds'],unaligned_mse=float(np.mean(r['noise_mse'])),scope='synthetic white noise; native read; no MOS, streaming or actual room claim'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['tiny','small','medium','rnnoise','deepfilter'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.track in ('tiny','small','medium'):moonshine(a.work,a.track);out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
    else:denoise(a.work,a.track)
