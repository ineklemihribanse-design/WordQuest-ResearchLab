"""LFM3 realtime V2: score actual returned PCM with frozen ASR, not text event alone.
Explicit end-of-turn; not native full duplex, not mobile latency, no recordings retained.
"""
import argparse,base64,hashlib,json,os,pathlib,re,resource,subprocess,tarfile,tempfile,time,urllib.request
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.sync.client import connect
from nextgen_candidate_admission import CATALOG,model_meta,verified,digest,emit
TAG='b11960'
def runtime(root):
    url='https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/'+TAG
    req=urllib.request.Request(url,headers={'User-Agent':'WordQuest-research','Accept':'application/vnd.github+json'})
    with urllib.request.urlopen(req,timeout=60) as f:meta=json.load(f)
    assert meta['tag_name']==TAG
    names=[a for a in meta['assets'] if re.fullmatch(r'llama-'+TAG+r'-bin-ubuntu-(?:cpu-)?x64\.tar\.gz',a['name'])]
    assert len(names)==1
    a=names[0];assert a['browser_download_url'].startswith('https://github.com/ggml-org/llama.cpp/releases/download/'+TAG+'/')
    assert 0<a['size']<=512*1024**2 and re.fullmatch(r'sha256:[0-9a-f]{64}',a.get('digest',''))
    p=root/'runtime.tar.gz'
    with urllib.request.urlopen(a['browser_download_url'],timeout=180) as f,p.open('wb') as o:
        n=0
        while True:
            b=f.read(1024**2)
            if not b:break
            n+=len(b);assert n<=a['size'];o.write(b)
    assert p.stat().st_size==a['size'] and digest(p)==a['digest'].split(':')[1]
    target=root/'runtime';target.mkdir()
    with tarfile.open(p) as t:t.extractall(target,filter='data')
    servers=list(target.rglob('llama-server'));apps=list(target.rglob('llama'))
    if servers:assert len(servers)==1;cmd=[str(servers[0])]
    else:assert len(apps)==1;cmd=[str(apps[0]),'serve']
    emit(event='runtime_verified',tag=TAG,sha256=digest(p),asset=a['name'])
    return cmd,dict(os.environ,LD_LIBRARY_PATH=str(pathlib.Path(cmd[0]).parent))
def fixture(text,root):
    p=root/'synthetic.wav'
    subprocess.run(['espeak-ng','-v','en-us','-s','150','-w',str(p),text],check=True,timeout=30)
    x,sr=sf.read(p,dtype='float32');assert x.ndim==1 and sr>0
    import math
    g=math.gcd(sr,16000);v=resample_poly(x,16000//g,sr//g)
    return (np.clip(v,-.99,.99)*32767).astype('<i2')
def run(key,root):
    repo=CATALOG[key];m=model_meta(repo);assert not m.private and not m.gated
    license=verified(repo,m,'LICENSE',root,1024**2)
    text=license.read_text()
    assert 'Liquid' in text and 'License' in text
    emit(event='research_license_review_required',repo=repo,revision=m.sha,license_sha256=digest(license),scope='public local evaluation only, no redistribution or license acceptance on behalf of owner')
    # Model and projector both verified from same revision, not mutable -hf runtime download.
    stem='LFM3-Audio-2B' if key=='omni_audio' else 'LFM3-Omni-2B'
    model=verified(repo,m,stem+'-Q4_K_M.gguf',root)
    proj=verified(repo,m,'mmproj-'+stem+'-Q8_0.gguf',root)
    emit(event='gguf_assets',key=key,revision=m.sha,bytes=model.stat().st_size+proj.stat().st_size,model_sha256=digest(model),projector_sha256=digest(proj))
    from duplex_pipeline import zipformer
    asr=zipformer(root)
    def transcribe(chunks,rate):
        import math
        if not chunks:return ""
        raw=np.frombuffer(b"".join(chunks),dtype="<i2").astype(np.float32)/32768
        assert 8000<=rate<=48000 and len(raw)<=rate*120
        g=math.gcd(rate,16000);x=resample_poly(raw,16000//g,rate//g).astype(np.float32)
        stream=asr.create_stream()
        for i in range(0,len(x),320):
            stream.accept_waveform(16000,x[i:i+320])
            while asr.is_ready(stream):asr.decode_stream(stream)
        stream.accept_waveform(16000,np.zeros(8000,dtype=np.float32));stream.input_finished()
        while asr.is_ready(stream):asr.decode_stream(stream)
        return asr.get_result(stream)
    cmd,env=runtime(root);args=cmd+['-m',str(model),'--mmproj',str(proj),'--host','127.0.0.1','--port','8099','-c','4096','-t','2','--temp','0','--reasoning','off']
    with (root/'server.log').open('w') as log:
        server=subprocess.Popen(args,stdout=log,stderr=log,env=env)
        try:
            until=time.monotonic()+180
            while time.monotonic()<until:
                assert server.poll() is None,'server exited'
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8099/health',timeout=2) as f:
                        if f.status==200:break
                except OSError:pass
                time.sleep(1)
            else:raise TimeoutError('server startup')
            cases=[
                ('What does enormous mean?',r'\b(big|large|huge)\b'),
                ('What is the opposite of hot?',r'\bcold\b'),
                ('What does purchase mean?',r'\b(buy|buying)\b'),
                ('What does exhausted mean?',r'\b(tired|energy)\b'),
                ('What is the plural of child?',r'\bchildren\b'),
                ('What is the past tense of go?',r'\bwent\b'),
                ('What is the opposite of early?',r'\blate\b'),
                ('What does reliable mean?',r'\b(trust|depend|count on)\b'),
                ('What is the opposite of empty?',r'\bfull\b'),
                ('What is the comparative form of tall?',r'\btaller\b'),
                ('What is the past tense of eat?',r'\bate\b'),
                ('What is the plural of mouse?',r'\bmice\b')]
            policies={'generic':'You are Lena, a friendly English tutor. Reply in one short sentence in English.',
                'direct':'You are Lena, an English tutor. Listen to the full question. Answer the requested word, meaning or grammatical form directly in English in at most 12 words. Do not repeat the question. Example: What is the opposite of slow? The opposite is fast.'}
            results=[]
            for mode in ('text','audio'):
                for policy,instruction in policies.items():
                    for index,(prompt,pattern) in enumerate(cases):
                        with connect('ws://127.0.0.1:8099/v1/realtime',open_timeout=30,max_size=8*1024**2) as ws:
                            first=json.loads(ws.recv(timeout=30));assert first['type']=='session.created'
                            rate=first['session']['audio']['output']['format']['rate'];assert isinstance(rate,int) and 8000<=rate<=48000
                            ws.send(json.dumps(dict(type='session.update',session=dict(type='realtime',instructions=instruction,output_modalities=['text','audio'],max_output_tokens=100,audio={'input':{'format':{'type':'audio/pcm','rate':16000}}}))))
                            for _ in range(10):
                                msg=json.loads(ws.recv(timeout=30))
                                if msg['type']=='session.updated':
                                    rate=msg.get('session',{}).get('audio',{}).get('output',{}).get('format',{}).get('rate',rate);break
                                if msg['type']=='error':raise RuntimeError('session update rejected')
                            else:raise RuntimeError('no session.updated')
                            if mode=='audio':
                                pcm=fixture(prompt,root)
                                for i in range(0,len(pcm),1280):
                                    ws.send(json.dumps(dict(type='input_audio_buffer.append',audio=base64.b64encode(pcm[i:i+1280].tobytes()).decode())))
                                    time.sleep(len(pcm[i:i+1280])/16000)
                                t=time.perf_counter();ws.send(json.dumps(dict(type='input_audio_buffer.commit')))
                            else:
                                t=time.perf_counter();ws.send(json.dumps(dict(type='conversation.item.create',item=dict(type='message',role='user',content=[dict(type='input_text',text=prompt)]))))
                            ws.send(json.dumps(dict(type='response.create')))
                            chunks=[];first_audio=None;reply='';transcript='';end=time.monotonic()+90;types={}
                            while time.monotonic()<end:
                                msg=json.loads(ws.recv(timeout=30));typ=msg['type'];types[typ]=types.get(typ,0)+1
                                if typ=='error':raise RuntimeError('realtime response error')
                                if typ=='response.output_audio.delta':
                                    b=base64.b64decode(msg['delta'],validate=True);assert len(b)%2==0
                                    if b and first_audio is None:first_audio=(time.perf_counter()-t)*1000
                                    chunks.append(b)
                                elif typ=='response.output_text.delta':reply+=msg['delta']
                                elif typ=='response.output_audio_transcript.delta':transcript+=msg['delta']
                                elif typ=='response.done':break
                            else:raise TimeoutError('response')
                            total=(time.perf_counter()-t)*1000
                            heard=transcribe(chunks,rate)
                            r=dict(mode=mode,policy=policy,index=index,audio_samples=sum(len(b)//2 for b in chunks),sample_rate=rate,first_audio_ms=first_audio,text_hit=bool(re.search(pattern,reply,re.I)),transcript_hit=bool(re.search(pattern,transcript,re.I)),pcm_asr_hit=bool(re.search(pattern,heard,re.I)),pcm_asr_nonempty=bool(heard.strip()),total_ms=total,event_types=types)
                            results.append(r);emit(event='omni_v2_probe',key=key,**r)
            for mode in ('text','audio'):
                for policy in policies:
                    rr=[r for r in results if r['mode']==mode and r['policy']==policy];lat=[r['first_audio_ms'] for r in rr if r['first_audio_ms'] is not None]
                    emit(experiment='lfm3_realtime_v2',key=key,mode=mode,policy=policy,fixtures=len(rr),audio_success=len(lat),first_audio_p95_ms=float(np.percentile(lat,95)) if lat else None,pcm_asr_concept_hits=sum(r['pcm_asr_hit'] for r in rr),pcm_asr_nonempty=sum(r['pcm_asr_nonempty'] for r in rr),text_hits=sum(r['text_hit'] for r in rr),transcript_hits=sum(r['transcript_hit'] for r in rr),revision=m.sha,release_eligible=False,scope='same authored prompts; frozen ASR on returned PCM, ASR can confound concepts; synthetic input, explicit commit, no full-duplex or hardware timing')
        finally:
            server.terminate()
            try:server.wait(timeout=10)
            except subprocess.TimeoutExpired:server.kill();server.wait()
            print((root/'server.log').read_text(errors='replace')[-4000:],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',choices=['omni_audio','omni_vision'],required=True)
    with tempfile.TemporaryDirectory() as w:run(p.parse_args().key,pathlib.Path(w))
