"""Frozen-model comparisons, isolated standard CPU research.
Every model fetched at resolved revision with verified files. No private inputs or export.
"""
import argparse,collections,hashlib,io,pathlib,time
import numpy as np
from voice_real_pilot import out,digest,tokens,distance,license_is
from stream_scale import partition
from streaming_zipformer_queue import verify_file
def model_assets(api,repo,work,names,license_text):
    m=api.model_info(repo,revision='main',files_metadata=True)
    available={x.rfilename for x in m.siblings}
    assert 'LICENSE' in available,'missing license'
    lp=verify_file(api,repo,m,'LICENSE',work,'model')
    assert license_text.lower() in lp.read_text().lower(),'license mismatch'
    from huggingface_hub import snapshot_download
    missing=set(names)-available
    assert not missing,'missing assets: '+','.join(sorted(missing))
    specs={x.rfilename:x for x in m.siblings}
    assert all(isinstance(specs[n].size,int) for n in names),'unknown asset size'
    assert sum(specs[n].size for n in names)<=4*1024**3,'model asset budget'
    base=pathlib.Path(snapshot_download(repo,revision=m.sha,allow_patterns=names,token=False,cache_dir=work,max_workers=4))
    files={n:base/n for n in names}
    for n,p in files.items():
        spec=specs[n]
        if spec.lfs:assert digest(p)==spec.lfs.sha256,'LFS checksum: '+n
        else:
            b=p.read_bytes();assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==spec.blob_id,'git blob checksum: '+n
    out(dict(event='model_preflight',repo=repo,revision=m.sha,bytes=sum(p.stat().st_size for p in files.values())))
    return m,files
def cohort(work):
    import pyarrow.parquet as pq,soundfile as sf
    from huggingface_hub import HfApi
    api=HfApi(token=False);repo='openslr/librispeech_asr';rev='71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
    m=api.dataset_info(repo,revision=rev,files_metadata=True);assert license_is(m.card_data.license,'cc-by-4.0')
    p=verify_file(api,repo,m,'clean/train.100/0000.parquet',work,'dataset')
    rows=[];seen=set();sp=collections.Counter()
    for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['audio','speaker_id','text']):
        for r in batch.to_pylist():
            s=str(r['speaker_id'])
            if partition(s)!='dev' or sp[s]>=64:continue
            raw=r['audio']['bytes'];h=hashlib.sha256(raw).hexdigest()
            if h in seen:continue
            x,sr=sf.read(io.BytesIO(raw),dtype='float32')
            if sr!=16000 or x.ndim!=1 or not 1<=len(x)/sr<=15 or not np.isfinite(x).all():continue
            ref=tokens(r['text'])
            if not ref:continue
            rows.append((x,ref));sp[s]+=1;seen.add(h)
            if len(rows)>=128:break
        if len(rows)>=128:break
    assert len(rows)>=64 and len(sp)>=2
    out(dict(event='asr_cohort',records=len(rows),speakers=len(sp),hours=sum(len(x) for x,_ in rows)/57600000,source_revision=rev))
    return rows
def asr(work,track):
    import sherpa_onnx as so
    from huggingface_hub import HfApi
    api=HfApi(token=False);rows=cohort(work)
    if track=='moonshine':
        repo='csukuangfj/sherpa-onnx-moonshine-tiny-en-int8'
        names=['preprocess.onnx','encode.int8.onnx','uncached_decode.int8.onnx','cached_decode.int8.onnx','tokens.txt']
        m,f=model_assets(api,repo,work,names,'Permission is hereby granted')
        recognizer=so.OfflineRecognizer.from_moonshine(preprocessor=str(f[names[0]]),encoder=str(f[names[1]]),uncached_decoder=str(f[names[2]]),cached_decoder=str(f[names[3]]),tokens=str(f[names[4]]),num_threads=1,provider='cpu')
    else:
        repo='csukuangfj/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000'
        # Original source license checked independently; converted files verified by hash.
        origin=api.model_info('nvidia/parakeet-tdt_ctc-110m',files_metadata=True)
        assert license_is(origin.card_data.license,'cc-by-4.0'),'upstream license not approved'
        m=api.model_info(repo,revision='main',files_metadata=True)
        f={n:verify_file(api,repo,m,n,work,'model') for n in ('model.onnx','tokens.txt')}
        recognizer=so.OfflineRecognizer.from_nemo_ctc(model=str(f['model.onnx']),tokens=str(f['tokens.txt']),num_threads=1,provider='cpu')
    # Verify actual constructor and a real utterance before the full cohort.
    smoke=recognizer.create_stream();smoke.accept_waveform(16000,rows[0][0]);recognizer.decode_stream(smoke)
    assert isinstance(smoke.result.text,str),'ASR result API mismatch'
    out(dict(event='asr_smoke_ok',track=track,revision=m.sha))
    for snr in (None,10):
        errors=words=empty=0;lat=[];samples=0
        for i,(x,ref) in enumerate(rows):
            y=x.copy()
            if snr is not None:
                n=np.random.default_rng(762+i).normal(size=len(x)).astype('float32')
                y=np.clip(x+n*np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-12))/10**(snr/20),-1,1)
            s=recognizer.create_stream();t=time.perf_counter();s.accept_waveform(16000,y);recognizer.decode_stream(s);hyp=tokens(s.result.text);lat.append(time.perf_counter()-t)
            errors+=distance(ref,hyp);words+=len(ref);empty+=not hyp;samples+=len(x)
        out(dict(experiment=track+'_offline',revision=m.sha,snr_db=snr,records=len(rows),wer=errors/words,words=words,word_errors=errors,empty=empty,rtf=sum(lat)/(samples/16000),p95_ms=float(np.percentile(lat,95)*1000),scope='native read development; offline inference, not Moonshine v2 or Parakeet EOU streaming'))
def kokoro(work):
    import sherpa_onnx as so
    from huggingface_hub import HfApi
    api=HfApi(token=False);prompts=['Good job! Let us try again.','Take your time. What did you do yesterday?','Can you use the word in a sentence?','That is a good question. Let me explain the difference.']
    for mode,repo,file in [('fp32','csukuangfj/kokoro-multi-lang-v1_0','model.onnx'),('int8','csukuangfj/kokoro-int8-multi-lang-v1_0','model.int8.onnx')]:
        m=api.model_info(repo,revision='main',files_metadata=True)
        names=[file,'voices.bin','tokens.txt','lexicon-us-en.txt']+[s.rfilename for s in m.siblings if s.rfilename.startswith('espeak-ng-data/')]
        m,f=model_assets(api,repo,work,names,'Apache License')
        base=f[file].parent
        cfg=so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=so.OfflineTtsKokoroModelConfig(model=str(f[file]),voices=str(f['voices.bin']),tokens=str(f['tokens.txt']),data_dir=str(base/'espeak-ng-data'),lexicon=str(f['lexicon-us-en.txt']),lang='en-us'),num_threads=1,provider='cpu'),max_num_sentences=1)
        assert cfg.validate()
        tts=so.OfflineTts(cfg);warm=tts.generate('Hello.',sid=0,speed=1.)
        assert warm.sample_rate>0 and len(warm.samples)>0,'TTS smoke failed'
        out(dict(event='tts_smoke_ok',mode=mode,revision=m.sha,sample_rate=warm.sample_rate))
        for chunk in ('whole','first_sentence'):
            lat=[];rtf=[];clipped=0
            for text in prompts:
                parts=[text] if chunk=='whole' else [p.strip()+'.' for p in text.replace('!','.').replace('?','.').split('.') if p.strip()]
                start=time.perf_counter();samples=0;first=None
                for part in parts:
                    a=tts.generate(part,sid=0,speed=1.)
                    if first is None:first=time.perf_counter()-start
                    x=np.asarray(a.samples);assert len(x)>0 and np.isfinite(x).all();samples+=len(x);clipped+=int((np.abs(x)>=1).sum())
                lat.append(first);rtf.append((time.perf_counter()-start)/(samples/a.sample_rate))
            out(dict(experiment='kokoro_onnx',mode=mode,chunk=chunk,revision=m.sha,clips=len(prompts),first_return_p95_ms=float(np.percentile(lat,95)*1000),mean_rtf=float(np.mean(rtf)),clipped_samples=clipped,model_bytes=f[file].stat().st_size,scope='desktop warmed synchronous generation, fixed voice index; no MOS or device stop claim'))
        del tts
def teacher(work,track):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM,AutoTokenizer
    api=HfApi(token=False);repo='Qwen/Qwen3-'+track
    m=api.model_info(repo,revision='main',files_metadata=True);assert license_is(m.card_data.license,'apache-2.0')
    names=[s.rfilename for s in m.siblings if s.rfilename.endswith('.safetensors') or s.rfilename in ('config.json','generation_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','model.safetensors.index.json','chat_template.jinja')]
    f={n:verify_file(api,repo,m,n,work,'model') for n in names};base=f['config.json'].parent
    torch.set_num_threads(1);tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False);model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,use_safetensors=True,low_cpu_mem_usage=True).eval()
    smoke=tok('Hello',return_tensors='pt')
    with torch.inference_mode():result=model.generate(**smoke,do_sample=False,max_new_tokens=2,pad_token_id=tok.eos_token_id)
    assert result.shape[1]>smoke.input_ids.shape[1],'teacher smoke failed'
    out(dict(event='teacher_smoke_ok',model=repo,revision=m.sha))
    fixtures=[('A1','Explain the word book.',False),('A1','Ask me about my day.',False),('B1','Give one example of past tense.',False),('A2','I am still talking.',True),('A2','Can you repeat that?',False),('B2','I need an example of a conditional.',False)]
    for policy in ('prompt','hard_gate'):
        lat=[];wait_ok=0;short=0;n=0
        for level,text,active in fixtures:
            start=time.perf_counter()
            if active and policy=='hard_gate':reply='WAIT'
            else:
                prompt=tok.apply_chat_template([{'role':'system','content':f'You are an English teacher for CEFR {level}. Use at most 20 words. If the learner is still speaking, output exactly WAIT. Never invent a diagnosis.'},{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                inp=tok(prompt,return_tensors='pt')
                with torch.inference_mode():ids=model.generate(**inp,do_sample=False,max_new_tokens=40,pad_token_id=tok.eos_token_id)
                reply=tok.decode(ids[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip()
            lat.append(time.perf_counter()-start);wait_ok+=int(active and reply=='WAIT');short+=int(not active and len(tokens(reply))<=20);n+=not active
        out(dict(experiment='qwen3_teacher',model=repo,revision=m.sha,policy=policy,examples=len(fixtures),wait_exact=wait_ok,wait_cases=1,short_responses=short,nonwait_cases=n,p95_ms=float(np.percentile(lat,95)*1000),scope='authored fixture; no teacher-rated pedagogical quality or training'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['moonshine','parakeet','kokoro','0.6B','1.7B'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.track in ('moonshine','parakeet'):asr(a.work,a.track)
    elif a.track=='kokoro':kokoro(a.work)
    else:teacher(a.work,a.track)
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
