"""Actual research-only ONNX pack roundtrip. No distributed model artifact.
Runs existing pinned preparation script in CI, verifies manifest and model
bytes, writes temporary pack, reopens safely and compares ORT outputs.
Not Android runtime, real pronunciation accuracy, or rights approval."""
import argparse,hashlib,json,math,stat,subprocess,sys,tempfile,time,zipfile
from pathlib import Path,PurePosixPath
import numpy as np
import onnxruntime as ort
ASSETS={"baseline":"prepare_model.py","smartturn":"prepare_turn.py","silero":"prepare_vad.py"}
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def verify(root,name):
    d=json.loads((root/"manifest.json").read_text())
    p=root/"model.onnx"
    assert d["release_approved"] is False and d["bytes"]==p.stat().st_size and d["sha256"]==sha(p)
    assert (root/"NOTICE.txt").is_file() and (root/"NOTICE.txt").stat().st_size>0
    assert any((root/n).is_file() for n in ("LICENSE","LICENSE.txt","LICENSE.md","README.md"))
    if name=="baseline":
        v=d["vocab"];assert sorted(v.values())==list(range(d["channels"])) and v["[PAD]"]==d["blank"]
    if name=="smartturn":assert (root/"mel.f32").stat().st_size==201*80*4
    return d
def session(p):
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    return ort.InferenceSession(str(p),sess_options=opts,providers=["CPUExecutionProvider"])
def replay(name,s,d):
    rng=np.random.default_rng(762);lat=[];out=[]
    if name=="baseline":
        for n in (3200,16000,48000):
            x=rng.normal(size=(1,n)).astype("f");x=(x-x.mean())/max(float(x.std()),1e-7)
            for _ in range(3):
                t=time.perf_counter();y=s.run([d["output"]],{d["input"]:x})[0];lat.append((time.perf_counter()-t)*1000)
                assert y.ndim==3 and y.shape[0]==1 and y.shape[2 if d["layout"]=="BTC" else 1]==d["channels"]
                out.append(y)
    elif name=="smartturn":
        for _ in range(8):
            x=rng.normal(size=(1,80,800)).astype("f")
            t=time.perf_counter();y=s.run(None,{"input_features":x})[0];lat.append((time.perf_counter()-t)*1000)
            assert y.size==1 and 0<=y.item()<=1;out.append(y)
    else:
        state=np.zeros((2,1,128),np.float32);ctx=np.zeros((1,64),np.float32)
        for _ in range(12):
            x=np.concatenate([ctx,rng.normal(0,.03,(1,512)).astype("f")],axis=1)
            t=time.perf_counter();y,state=s.run(["output","stateN"],dict(input=x,state=state,sr=np.array(16000,dtype=np.int64)));lat.append((time.perf_counter()-t)*1000)
            assert y.shape==(1,1) and state.shape==(2,1,128) and 0<=y.item()<=1
            out.extend((y,state.copy()));ctx=x[:,-64:].copy()
    assert all(np.isfinite(y).all() for y in out)
    return out,float(np.percentile(lat,95))
def run(name):
    subprocess.run([sys.executable,"-u",str(ROOT/"android-lab"/ASSETS[name])],cwd=ROOT,check=True)
    root=ROOT/"android-lab/app/src/main/assets"/name
    d=verify(root,name);original=session(root/"model.onnx");before,p95=replay(name,original,d);del original
    with tempfile.TemporaryDirectory() as w:
        tmp=Path(w);pack=tmp/"research.zip";dest=tmp/"reopen";dest.mkdir()
        files=sorted(root.iterdir())
        assert all(p.is_file() and not p.is_symlink() for p in files)
        assert sum(p.stat().st_size for p in files)<=650*1024**2
        with zipfile.ZipFile(pack,"w",compression=zipfile.ZIP_STORED) as z:
            for p in files:z.write(p,p.name)
        with zipfile.ZipFile(pack) as z:
            seen=set()
            for i in z.infolist():
                p=PurePosixPath(i.filename)
                assert len(p.parts)==1 and not p.is_absolute() and i.filename not in seen and not stat.S_ISLNK(i.external_attr>>16)
                seen.add(i.filename)
                with z.open(i) as f,(dest/i.filename).open("wb") as o:
                    import shutil;shutil.copyfileobj(f,o,1024*1024)
        assert {p.name:sha(p) for p in files}=={p.name:sha(p) for p in dest.iterdir()}
        assert verify(dest,name)==d
        restored=session(dest/"model.onnx");after,restore_p95=replay(name,restored,d)
        assert len(before)==len(after)
        max_diff=max(float(np.max(np.abs(a-b))) for a,b in zip(before,after))
        assert max_diff<=1e-6
        print("REAL_MOBILE_PACK",json.dumps(dict(asset=name,source=d["source"],revision=d["revision"],model_bytes=d["bytes"],model_sha256=d["sha256"],pack_bytes=pack.stat().st_size,pack_sha256=sha(pack),files=len(files),output_arrays=len(after),max_abs_diff=max_diff,original_cpu_p95_ms=p95,reopened_cpu_p95_ms=restore_p95,host="Linux x86_64 ORT",actual_model_verified=True,android_runtime_verified=False,redistribution_approved=False,release_eligible=False,apk_built=False,scope="actual pinned model and temporary pack byte/numeric roundtrip; synthetic inputs, no model artifact exported"),allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--asset",choices=ASSETS,required=True);run(p.parse_args().asset)
