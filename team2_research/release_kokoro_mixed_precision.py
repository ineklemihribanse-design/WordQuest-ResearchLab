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
    # Isolate variants so a converter/runtime incompatibility cannot be mistaken for success.
    import onnx
    from onnxruntime.quantization import quantize_dynamic,QuantType
    from onnxconverter_common.float16 import convert_float_to_float16
    graph=onnx.load(str(fp),load_external_data=False)
    onnx.checker.check_model(graph)
    assert not any(t.data_location==onnx.TensorProto.EXTERNAL for t in graph.graph.initializer)
    initializers={t.name:t for t in graph.graph.initializer}
    # Only named MatMul nodes with constant FP32 weight, never activation-activation products.
    eligible=[]
    for n in graph.graph.node:
        if n.op_type=='MatMul' and n.name and len(n.input)==2 and n.input[1] in initializers:
            w=initializers[n.input[1]]
            if w.data_type==onnx.TensorProto.FLOAT and len(w.dims)==2:
                eligible.append((n.name,int(np.prod(w.dims))))
    assert len({n for n,_ in eligible})==len(eligible)
    emit(event='quantization_inventory',matmul_nodes=len(eligible),eligible_weight_elements=sum(v for _,v in eligible))
    variants=[('fp32',fp),('vendor_int8',quant)]
    for label in ('large_matmul_int8','all_matmul_int8','mixed_fp16'):
        target=cache/(label+'.onnx')
        try:
            if label=='mixed_fp16':
                # Preserve float32 external ABI and sensitive operators.
                mixed=convert_float_to_float16(graph,keep_io_types=True,op_block_list=['Resize','Range','Exp','Log','Softmax','ReduceMean','LayerNormalization','InstanceNormalization','Pow','Sqrt','Div','NonZero','TopK','CumSum','Min','Max','Clip','Pad','RoiAlign','NonMaxSuppression','TreeEnsembleClassifier','TreeEnsembleRegressor','ZipMap'],disable_shape_infer=False)
                onnx.save(mixed,str(target));del mixed
            else:
                nodes=[n for n,v in eligible if label=='all_matmul_int8' or v>=262144]
                if not nodes:raise ValueError('no eligible constant MatMul')
                quantize_dynamic(str(fp),str(target),op_types_to_quantize=['MatMul'],nodes_to_quantize=nodes,per_channel=True,weight_type=QuantType.QInt8,extra_options={'MatMulConstBOnly':True})
            onnx.checker.check_model(str(target))
            assert 0<target.stat().st_size<=fp.stat().st_size*1.10
            variants.append((label,target))
            emit(event='variant_created',variant=label,bytes=target.stat().st_size,sha256=digest(target))
        except Exception as exc:
            emit(event='variant_conversion_failed',variant=label,error_type=type(exc).__name__,detail=str(exc)[:300],release_eligible=False)
    del graph,initializers;gc.collect()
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
        emit(experiment='kokoro_mixed_precision',variant=label,pairs=len(b),model_bytes=n,relative_size_reduction=1-n/size,p95_rtf=p95,median_rtf=float(np.median([r['rtf'] for r in b.values()])),p95_first_buffer_ms=float(np.percentile([r['ms'] for r in b.values()],95)),duration_ratio_range=[min(ratios),max(ratios)],max_rms_delta_db=max(rms),signal_gate=bool(signal),technical_candidate=bool(label!='fp32' and signal and n<=.8*size and p95<=1.15*ref_p95),release_eligible=False,scope='CPU signal and latency only; no listening or Android validation')
    emit(event='mixed_precision_summary',successful_variants=sorted(results),attempted_variants=['fp32','vendor_int8','large_matmul_int8','all_matmul_int8','mixed_fp16'],release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
