"""Team 2 standalone endpoint and voice inference pilots; aggregate development metrics only."""
import argparse, io, pathlib, time, unittest, math
import numpy as np
from voice_real_pilot import counts, digest, license_is, out
from huggingface_hub import HfApi, hf_hub_download

def verified_file(repo, meta, name, work, dataset=False):
    spec=next(x for x in meta.siblings if x.rfilename==name)
    path=hf_hub_download(repo,name,revision=meta.sha,repo_type='dataset' if dataset else 'model',cache_dir=work)
    sha=digest(path)
    if spec.lfs:
        if sha!=spec.lfs.sha256: raise ValueError('checksum mismatch')
    else:
        import hashlib
        b=pathlib.Path(path).read_bytes()
        if hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()!=spec.blob_id: raise ValueError('git blob checksum mismatch')
    return path,sha

def endpoint(work):
    import onnxruntime as ort
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly
    from transformers import WhisperFeatureExtractor
    api=HfApi()
    repo='pipecat-ai/smart-turn-data-v3.2-test'
    meta=api.dataset_info(repo,revision='dfc179241fee65b0efe81ca37786f41ce26f38ec',files_metadata=True)
    assert license_is(meta.card_data.license,'cc-by-4.0')
    names=sorted(s.rfilename for s in meta.siblings if s.rfilename.endswith('.parquet'))
    if not names: raise ValueError('no data')
    import os
    cap=int(os.environ.get('TEAM2_ENDPOINT_PER_CLASS','60'))
    if not 60<=cap<=500:raise ValueError('bounded endpoint cap')
    rows=[]; n={False:0,True:0}; hashes=set()
    from collections import Counter
    for name in names[:4]:
        p,sha=verified_file(repo,meta,name,work,True)
        out(dict(experiment='turn_source',revision=meta.sha,sha256=sha,license='CC BY 4.0',source=repo,scope='publisher test subset, no speaker identifiers; not independent WordQuest acceptance'))
        observed=Counter()
        for batch in pq.ParquetFile(p).iter_batches(batch_size=32,columns=['audio','language','endpoint_bool','synthetic']):
            for r in batch.to_pylist():
                language=str(r['language']).lower().replace('_','-')
                observed[(language,str(r['synthetic']))]+=1
                if r['synthetic'] is not False or not (language in ('en','eng','english') or language.startswith('en-')) or r['endpoint_bool'] is None: continue
                label=bool(r['endpoint_bool'])
                if n[label]>=cap: continue
                data=r['audio']['bytes']
                import hashlib
                key=hashlib.sha256(data).hexdigest()
                if key in hashes: continue
                x,sr=sf.read(io.BytesIO(data),dtype='float32')
                if x.ndim>1: x=x.mean(1)
                if sr!=16000:
                    g=math.gcd(sr,16000); x=resample_poly(x,16000//g,sr//g)
                if not len(x): continue
                hashes.add(key);rows.append((x.astype('float32')[-128000:],label));n[label]+=1
            if min(n.values())>=cap: break
        out(dict(experiment='turn_cohort_scan',source_shard=name,counts={str(k):v for k,v in observed.items()},complete=n[True],incomplete=n[False]))
        if min(n.values())>=cap: break
    out(dict(experiment='turn_coverage',complete=n[True],incomplete=n[False],target_per_class=cap,hours=sum(len(x) for x,_ in rows)/57600000,scope='publisher test; no training or independent acceptance'))
    if min(n.values())<10: raise ValueError('insufficient non-synthetic English records after bounded four-shard scan')
    model='pipecat-ai/smart-turn-v3';m=api.model_info(model,revision='f766f81d3cfdf7737ac64aad813d91bbfd56bf93',files_metadata=True)
    assert license_is(m.card_data.license,'bsd-2-clause')
    extractor=WhisperFeatureExtractor(chunk_length=8)
    predictions=[]; timings=[]
    for name in ['smart-turn-v3.1-cpu.onnx','smart-turn-v3.2-cpu.onnx']:
        f,h=verified_file(model,m,name,work)
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        sess=ort.InferenceSession(f,sess_options=opts,providers=['CPUExecutionProvider'])
        probs=[];times=[]
        for x,label in rows:
            t=time.perf_counter()
            features=extractor(np.pad(x,(max(0,128000-len(x)),0))[-128000:],sampling_rate=16000,return_tensors='np',padding='max_length',max_length=128000,truncation=True,do_normalize=True).input_features.astype('float32')
            v=float(sess.run(None,{'input_features':features})[0].item())
            if not 0<=v<=1: raise ValueError('invalid probability')
            probs.append(v);times.append(time.perf_counter()-t)
        predictions.append(np.array(probs));timings.append(np.array(times))
        result=counts([label for _,label in rows],np.array(probs)>.5)
        out(dict(experiment='smart_turn',model=name,revision=m.sha,sha256=h,threshold=.5,clips=len(rows),metrics=result,early_cut_rate=result['far'],p95_cpu_ms=float(np.percentile(times,95)*1000),scope='publisher test; no threshold tuning or speaker-disjoint claim'))
    result=counts([label for _,label in rows],(predictions[0]>.5)&(predictions[1]>.5))
    out(dict(experiment='smart_turn_consensus',threshold=.5,clips=len(rows),metrics=result,early_cut_rate=result['far'],p95_cpu_ms=float(np.percentile(timings[0]+timings[1],95)*1000),scope='publisher test development only'))
def voice(work):
    import torch
    from kokoro import KModel,KPipeline
    torch.set_num_threads(1)
    api=HfApi();repo='hexgrad/Kokoro-82M'
    m=api.model_info(repo,revision='main',files_metadata=True)
    assert license_is(m.card_data.license,'apache-2.0')
    required=['config.json','kokoro-v1_0.pth']+['voices/'+v+'.pt' for v in ('af_heart','af_bella','bf_emma','bf_isabella')]
    missing=set(required)-{x.rfilename for x in m.siblings}
    if missing: raise ValueError('Missing verified model assets: '+str(sorted(missing)))
    out(dict(experiment='kokoro_preflight',revision=m.sha,license='Apache-2.0',assets=len(required)))
    config,_=verified_file(repo,m,'config.json',work)
    weights,h=verified_file(repo,m,'kokoro-v1_0.pth',work)
    model=KModel(repo_id=repo,config=config,model=weights).cpu().eval()
    texts=['Take your time. What did you do yesterday?','Great effort! Try saying it again.','The past tense of go is went.']
    for lang,voices in [('a',['af_heart','af_bella']),('b',['bf_emma','bf_isabella'])]:
        pipe=KPipeline(lang_code=lang,repo_id=repo,model=model,device='cpu')
        for name in voices:
            f,vh=verified_file(repo,m,'voices/'+name+'.pt',work)
            pack=torch.load(f,map_location='cpu',weights_only=True)
            for speed in (.85,1.0,1.15):
                first=[];dur=[];elapsed=[];clipped=total=0
                for text in texts:
                    t=time.perf_counter();parts=[]
                    with torch.inference_mode():
                        for _,_,audio in pipe(text,voice=pack,speed=speed):
                            if not parts: first.append(time.perf_counter()-t)
                            a=audio.detach().cpu().numpy()
                            if not np.isfinite(a).all(): raise ValueError('nonfinite audio')
                            parts.append(a)
                    if not parts: raise ValueError('empty output')
                    samples=np.concatenate(parts);duration=len(samples)/24000
                    dur.append(duration);elapsed.append(time.perf_counter()-t);clipped+=int(np.sum(np.abs(samples)>=1));total+=len(samples)
                out(dict(experiment='kokoro',voice=name,speed=speed,revision=m.sha,model_sha256=h,voice_sha256=vh,clips=len(texts),first_chunk_p95_ms=float(np.percentile(first,95)*1000),rtf=sum(elapsed)/sum(dur),clipped=clipped,samples=total,scope='desktop inference; no MOS or device playback cancellation claim'))
class Test(unittest.TestCase):
    def test_early_cut(self): self.assertEqual(counts([0,1],[1,1])['far'],1)
    def test_no_license(self): self.assertFalse(license_is(None,'apache-2.0'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--track',choices=['endpoint','voice'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test and not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Test)).wasSuccessful(): raise SystemExit(1)
    a.work.mkdir(parents=True,exist_ok=True)
    out(dict(status='START',track=a.track,release_eligible=False,script_sha256=digest(__file__)))
    globals()[a.track](a.work)
    out(dict(status='EXECUTION_COMPLETE',track=a.track,release_eligible=False))
if __name__=='__main__': main()
