"""Paired same-host phoneme lifecycle parity, with frozen tolerances.
Actual pinned HuBERT INT8 and public Moonshine example; no tensor export.
Tests reload, repeated warm calls and single-thread fallback separately.
CTC output is not a diagnosis; no accepted downstream diagnostic policy."""
import argparse,gc,hashlib,json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from real_mobile_pack_v1 import ROOT,verify
from real_multifile_pack_v1 import verify as verify_multi,moon_sample
ATOL=1e-5
RTOL=1e-4
def emit(tag,**data):print(tag,json.dumps(data,allow_nan=False),flush=True)
def session(p,threads):
    opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
    opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(p),sess_options=opts,providers=["CPUExecutionProvider"])
def hasharray(x):return hashlib.sha256(x.tobytes()).hexdigest()
def run(contract):
    sys.path.insert(0,str(contract))
    from joint_phone_parity_v1 import compare
    for name in ("prepare_model.py","prepare_moonshine.py"):
        subprocess.run([sys.executable,"-u",str(ROOT/"android-lab"/name)],cwd=ROOT,check=True)
    assets=ROOT/"android-lab/app/src/main/assets"
    d=verify(assets/"baseline","baseline");m,_=verify_multi(assets/"moonshine","moonshine")
    assert d["precision"]=="INT8" and d["sha256"]=="87d0debefeef6ebbc2b5e5bcdafeeebf171714c424abe517c66cedac198eba06"
    assert d["vocab"]["[PAD]"]==d["blank"]==40
    model=assets/"baseline/model.onnx"
    raw=moon_sample(m);p=np.rint(np.clip(raw,-1,32767/32768)*32768).astype("<i2")
    p=np.pad(p,(0,(-len(p))%320)).astype("<i2")
    rng=np.random.default_rng(762)
    noise=np.rint(np.clip(p.astype("f")/32768+rng.normal(0,.012,len(p)),-1,32767/32768)*32768).astype("<i2")
    inputs={}
    for name,pcm in (("original",p),("short",p[:min(len(p),32000)]),("noisy",noise)):
        x=pcm.astype("f")/32768;x=(x-x.mean())/max(float(x.std()),1e-7)
        inputs[name]=np.ascontiguousarray(x.reshape(1,-1))
    def infer(s,x):
        t=time.perf_counter();y=s.run([d["output"]],{d["input"]:x})[0];ms=(time.perf_counter()-t)*1000
        if d["layout"]=="BCT":y=y.transpose(0,2,1)
        assert y.shape[0]==1 and y.shape[2]==d["channels"] and np.isfinite(y).all()
        return np.ascontiguousarray(y),ms
    emit("PARITY_CONFIG",model_sha256=d["sha256"],ort=ort.__version__,provider="CPUExecutionProvider",atol=ATOL,rtol=RTOL,input_hashes={k:hasharray(v) for k,v in inputs.items()},blank_id=d["blank"],scope="paired same runner, derived cases, no independent accuracy")
    rows=[]
    for threads in (2,1):
        resident=session(model,threads)
        gold={k:infer(resident,x)[0] for k,x in inputs.items()}
        for rep in range(4):
            for name,x in inputs.items():
                a=gold[name]
                for mode in ("warm","reload"):
                    t=time.perf_counter();s=resident if mode=="warm" else session(model,threads)
                    load=(time.perf_counter()-t)*1000
                    b,ms=infer(s,x)
                    r=compare(a,b,blank_id=d["blank"],atol=ATOL,rtol=RTOL)
                    row=dict(threads=threads,mode=mode,case=name,repeat=rep,exact_hash=hasharray(a)==hasharray(b),load_ms=load,inference_ms=ms,**r)
                    rows.append(row);emit("PAIRED_PHONE",**row)
                    del s,b
                    if mode=="reload":gc.collect()
        del resident,gold;gc.collect()
    for threads in (2,1):
        for mode in ("warm","reload"):
            rs=[r for r in rows if r["threads"]==threads and r["mode"]==mode]
            assert len(rs)==12
            emit("PAIRED_SUMMARY",threads=threads,mode=mode,cases=len(rs),exact=sum(r["exact_hash"] for r in rs),within_tolerance=sum(r["numeric_within_tolerance"] for r in rs),ctc_equal=sum(r["ctc_equal"] for r in rs),frame_mismatches=sum(r["frame_mismatches"] for r in rs),research_parity=sum(r["research_parity"] for r in rs),max_abs=max(r["max_abs"] for r in rs),p95_inference_ms=float(np.percentile([r["inference_ms"] for r in rs],95)),p95_load_ms=float(np.percentile([r["load_ms"] for r in rs],95)),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,downstream_diagnosis_verified=False,release_eligible=False)
    emit("PAIRED_TERMINAL",tested=len(rows),skipped=0,release_eligible=False,physical_device=False,scope="one public recording three derived cases; no real diagnostic policy or Android validation")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--contract",type=Path,required=True);run(p.parse_args().contract)
