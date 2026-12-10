"""Compare pinned Kokoro FP32 and INT8 using identical frontend assets and prompts.
CPU research only: no Android build, no audio export, no perceptual-quality claim.
"""
import hashlib,json,pathlib,tempfile,time,gc
import numpy as np
from huggingface_hub import HfApi,hf_hub_download
import sherpa_onnx as sherpa
FP=('csukuangfj/kokoro-multi-lang-v1_0','f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b')
INT=('csukuangfj/kokoro-int8-multi-lang-v1_0','2a360693d79b88b49b88e29aec2b53577f41f206')
PROMPTS=('Ship. Sheep. Three. Tree.','I would like to practise English today.','Could you explain the difference between these words?','She has been studying for two hours.','First, read the sentence. Then say it aloud.','The weather is wonderful, although it is cold.')
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(work):
    api=HfApi(token=False);cache=pathlib.Path(work)
    def meta(pair):
        r,v=pair;m=api.model_info(r,revision=v,files_metadata=True)
        assert m.sha==v and not m.private and not m.gated
        return {s.rfilename:s for s in m.siblings}
    fs=meta(FP);qs=meta(INT)
    def fetch(pair,s):
        assert isinstance(s.size,int) and 0<s.size<=500*1024**2
        p=pathlib.Path(hf_hub_download(pair[0],s.rfilename,revision=pair[1],cache_dir=cache,token=False))
        assert p.stat().st_size==s.size
        if s.lfs:assert digest(p)==s.lfs.sha256
        else:
            raw=p.read_bytes();assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==s.blob_id
        return p
    for pair,ss in ((FP,fs),(INT,qs)):
        license=fetch(pair,ss['LICENSE']).read_text()
        assert 'Apache' in license or 'MIT License' in license
    candidates=[s for n,s in qs.items() if '/' not in n and n.endswith('.onnx') and 'int8' in n.lower()]
    if not candidates:
        candidates=[s for n,s in qs.items() if n=='model.onnx' and s.size<fs['model.onnx'].size]
    assert len(candidates)==1,'unexpected quantized model inventory'
    fp=fetch(FP,fs['model.onnx']);quant=fetch(INT,candidates[0])
    assert digest(fp)=='b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11'
    assert quant.stat().st_size<fp.stat().st_size
    required=['voices.bin','tokens.txt','lexicon-us-en.txt','lexicon-gb-en.txt']
    required += sorted(n for n in qs if n.startswith('espeak-ng-data/') and qs[n].size)
    assert 10<len(required)<1000 and sum(qs[n].size for n in required)<150*1024**2
    paths={n:fetch(INT,qs[n]) for n in required};root=paths['voices.bin'].parent
    assert digest(paths['voices.bin'])=='1c5a5b983d3d50d8586d437a51f3faa2da7919ce76a013c081e65671a3447c29'
    assert all(p==root/n for n,p in paths.items())
    emit(event='kokoro_sources',fp_revision=FP[1],int8_revision=INT[1],fp_bytes=fp.stat().st_size,int8_bytes=quant.stat().st_size,int8_sha256=digest(quant),frontend_bytes=sum(p.stat().st_size for p in paths.values()),scope='pinned source integrity; redistribution rights not independently adjudicated')
    # Keep original graph ordering, subgraphs and FP32 computation.
    # Compress only large immutable root initializers, restore FP32 through
    # explicit constant Cast/DequantizeLinear nodes before original operations.
    import onnx
    from onnx import numpy_helper,helper,TensorProto
    variants=[('fp32',fp),('vendor_int8',quant)]
    for label,kind,min_elements in [('storage_fp16','fp16',65536),('storage_int8','int8',65536),('storage_fp16_large','fp16',262144)]:
        target=cache/(label+'.onnx')
        try:
            g=onnx.load(str(fp),load_external_data=False)
            onnx.checker.check_model(g)
            assert next(x.version for x in g.opset_import if x.domain in ('','ai.onnx'))>=13
            assert not any(t.data_location==TensorProto.EXTERNAL for t in g.graph.initializer)
            inputs={x.name for x in g.graph.input};orig=list(g.graph.node)
            used=set(inputs)|{t.name for t in g.graph.initializer}|{x for n in orig for x in list(n.input)+list(n.output)}
            keep=[];prefix=[];converted=0;original_bytes=0;storage_bytes=0
            for t in g.graph.initializer:
                if t.name in inputs or t.data_type!=TensorProto.FLOAT or len(t.dims)<2 or np.prod(t.dims)<min_elements:
                    keep.append(t);continue
                a=numpy_helper.to_array(t)
                if not np.isfinite(a).all() or (kind=='fp16' and np.max(np.abs(a))>65504):
                    keep.append(t);continue
                p='__wq_storage_'+str(converted)
                assert not any(p+suffix in used for suffix in ('_w','_s','_z'))
                if kind=='fp16':
                    q=a.astype(np.float16)
                    keep.append(numpy_helper.from_array(q,p+'_w'))
                    prefix.append(helper.make_node('Cast',[p+'_w'],[t.name],name=p+'_cast',to=TensorProto.FLOAT))
                    storage_bytes+=q.nbytes
                else:
                    axes=tuple(range(1,a.ndim));amax=np.max(np.abs(a),axis=axes)
                    scale=np.where(amax>0,amax/127,1.).astype(np.float32)
                    if not np.isfinite(scale).all() or np.any(scale<=0):
                        keep.append(t);continue
                    q=np.clip(np.rint(a/scale.reshape((-1,)+(1,)*(a.ndim-1))),-127,127).astype(np.int8)
                    zp=np.zeros(scale.shape,dtype=np.int8)
                    keep.extend([numpy_helper.from_array(q,p+'_w'),numpy_helper.from_array(scale,p+'_s'),numpy_helper.from_array(zp,p+'_z')])
                    prefix.append(helper.make_node('DequantizeLinear',[p+'_w',p+'_s',p+'_z'],[t.name],name=p+'_dq',axis=0))
                    storage_bytes+=q.nbytes+scale.nbytes+zp.nbytes
                converted+=1;original_bytes+=a.nbytes
            assert converted>0
            del g.graph.initializer[:];g.graph.initializer.extend(keep)
            del g.graph.node[:];g.graph.node.extend(prefix+orig)
            # Original control-flow nodes and external ABI remain byte-identical.
            assert [n.SerializeToString() for n in g.graph.node[len(prefix):]]==[n.SerializeToString() for n in orig]
            onnx.checker.check_model(g);onnx.save(g,str(target));del g,keep,prefix,orig;gc.collect()
            onnx.checker.check_model(str(target))
            variants.append((label,target))
            emit(event='variant_created',variant=label,bytes=target.stat().st_size,sha256=digest(target),converted_tensors=converted,original_tensor_bytes=original_bytes,stored_tensor_bytes=storage_bytes)
        except Exception as exc:
            emit(event='variant_conversion_failed',variant=label,error_type=type(exc).__name__,detail=str(exc)[:300],release_eligible=False)
    # Fixed six prompts and two voices; identical settings for every variant.
    results={}
    for label,p in variants:
        try:
            rows={}
            for voice,accent,sid in [('Nicole','us',6),('Emma','gb',21)]:
                k=sherpa.OfflineTtsKokoroModelConfig(model=str(p),voices=str(root/'voices.bin'),tokens=str(root/'tokens.txt'),data_dir=str(root/'espeak-ng-data'),lexicon=str(root/('lexicon-'+accent+'-en.txt')))
                cfg=sherpa.OfflineTtsConfig(model=sherpa.OfflineTtsModelConfig(kokoro=k,num_threads=2,provider='cpu',debug=False),max_num_sentences=1)
                assert cfg.validate()
                engine=sherpa.OfflineTts(cfg)
                warm=engine.generate('Hello.',sid=sid,speed=1.)
                assert warm.sample_rate==24000 and len(warm.samples)>100
                for i,prompt in enumerate(PROMPTS):
                    start=time.perf_counter();a=engine.generate(prompt,sid=sid,speed=1.);elapsed=time.perf_counter()-start
                    x=np.asarray(a.samples,dtype=np.float32)
                    assert a.sample_rate==24000 and 100<len(x)<=60*24000 and np.isfinite(x).all()
                    duration=len(x)/24000;rms=float(np.sqrt(np.mean(x*x)));assert rms>1e-5
                    rows[(voice,i)]=dict(duration=duration,rms=rms,rtf=elapsed/duration,ms=elapsed*1000,clipping=float(np.mean(np.abs(x)>=.999)))
                del engine;gc.collect()
            results[label]=(p.stat().st_size,rows)
        except Exception as exc:
            emit(event='variant_runtime_failed',variant=label,error_type=type(exc).__name__,detail=str(exc)[:300],release_eligible=False)
            if label=='fp32':raise
    size,a=results['fp32'];assert len(a)==12
    ref_p95=float(np.percentile([r['rtf'] for r in a.values()],95))
    for label,(n,b) in results.items():
        assert a.keys()==b.keys()
        ratios=[b[k]['duration']/a[k]['duration'] for k in a]
        rms=[abs(20*np.log10(b[k]['rms']/a[k]['rms'])) for k in a]
        p95=float(np.percentile([r['rtf'] for r in b.values()],95))
        clip=max(r['clipping'] for r in b.values())
        signal=all(.8<=v<=1.2 for v in ratios) and max(rms)<=6 and clip<=.01
        emit(experiment='kokoro_weight_storage',variant=label,pairs=len(b),model_bytes=n,relative_size_reduction=1-n/size,p95_rtf=p95,median_rtf=float(np.median([r['rtf'] for r in b.values()])),p95_first_buffer_ms=float(np.percentile([r['ms'] for r in b.values()],95)),duration_ratio_range=[min(ratios),max(ratios)],max_rms_delta_db=max(rms),signal_gate=bool(signal),technical_candidate=bool(label!='fp32' and signal and n<=.8*size and p95<=1.15*ref_p95),release_eligible=False,scope='CPU signal and latency only; no listening or Android validation')
    emit(event='mixed_precision_summary',successful_variants=sorted(results),attempted_variants=['fp32','vendor_int8','storage_fp16','storage_int8','storage_fp16_large'],release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
