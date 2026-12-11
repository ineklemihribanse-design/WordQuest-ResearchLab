"""Verify actual DNSMOS, Kokoro and Moonshine research assets through
temporary package roundtrip. No APK, model distribution or device claim."""
import argparse,hashlib,json,stat,subprocess,sys,tempfile,time,zipfile,shutil
from pathlib import Path,PurePosixPath
import numpy as np
from real_mobile_pack_v1 import ROOT,sha,session
ASSETS={"dnsmos":"prepare_quality.py","lena":"prepare_lena.py","moonshine":"prepare_moonshine.py"}
def files(root):
    result={}
    for p in root.rglob("*"):
        if p.is_symlink():raise ValueError("symlink")
        if p.is_file():result[p.relative_to(root).as_posix()]=p
    return result
def verify(root,name):
    d=json.loads((root/"manifest.json").read_text());assert d["release_approved"] is False
    inventory=files(root)
    assert "NOTICE.txt" in inventory and inventory["NOTICE.txt"].stat().st_size>0
    assert any(k in inventory for k in ("LICENSE","LICENSE.txt","MODEL-LICENSE.txt"))
    expected=d.get("files",{"model.onnx":dict(bytes=d.get("bytes"),sha256=d.get("sha256"))})
    for n,v in expected.items():
        assert n in inventory and inventory[n].stat().st_size==v["bytes"] and sha(inventory[n])==v["sha256"]
    if name=="lena":assert set(expected)==set(inventory)-{"manifest.json"}
    if name=="moonshine":assert set(inventory)==set(expected)|{"manifest.json","NOTICE.txt","LICENSE.txt"}
    assert sum(p.stat().st_size for p in inventory.values())<600*1024**2
    return d,inventory
def moon_sample(d):
    import soundfile as sf
    from huggingface_hub import HfApi,hf_hub_download
    n="test_wavs/0.wav";info=HfApi(token=False).model_info(d["source"],revision=d["revision"],files_metadata=True)
    assert info.sha==d["revision"]
    spec=next(v for v in info.siblings if v.rfilename==n)
    p=Path(hf_hub_download(d["source"],n,revision=d["revision"],token=False))
    assert 0<spec.size<10*1024**2 and p.stat().st_size==spec.size
    if spec.lfs:assert sha(p)==spec.lfs.sha256
    else:
        b=p.read_bytes();assert hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()==spec.blob_id
    x,sr=sf.read(p,dtype="float32");assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
    return x
def replay(root,name,d,sample):
    out=[];lat=[];rng=np.random.default_rng(762)
    if name=="dnsmos":
        e=session(root/"model.onnx")
        for _ in range(5):
            x=rng.normal(0,.05,(1,144160)).astype("f")
            t=time.perf_counter();y=e.run(None,{d["input"]:x})[0];lat.append((time.perf_counter()-t)*1000)
            assert y.shape in ((1,3),(3,)) and np.isfinite(y).all();out.append(y)
    elif name=="lena":
        import sherpa_onnx as so
        for accent,sid in (("us",6),("gb",21)):
            k=so.OfflineTtsKokoroModelConfig(model=str(root/"model.onnx"),voices=str(root/"voices.bin"),tokens=str(root/"tokens.txt"),data_dir=str(root/"espeak-ng-data"),lexicon=str(root/("lexicon-"+accent+"-en.txt")))
            cfg=so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=k,num_threads=2,provider="cpu",debug=False),max_num_sentences=1)
            assert cfg.validate();e=so.OfflineTts(cfg)
            for text in ("Ship. Sheep. Three. Tree.","Please try again."):
                t=time.perf_counter();a=e.generate(text,sid=sid,speed=1.0);lat.append((time.perf_counter()-t)*1000)
                x=np.asarray(a.samples,dtype=np.float32);assert a.sample_rate==24000 and x.size>100 and np.isfinite(x).all() and np.mean(x*x)>1e-10;out.append(x)
            del e
    else:
        import sherpa_onnx as so
        e=so.OfflineRecognizer.from_moonshine(preprocessor=str(root/"preprocess.onnx"),encoder=str(root/"encode.int8.onnx"),uncached_decoder=str(root/"uncached_decode.int8.onnx"),cached_decoder=str(root/"cached_decode.int8.onnx"),tokens=str(root/"tokens.txt"),num_threads=2,provider="cpu")
        for _ in range(3):
            s=e.create_stream();s.accept_waveform(16000,sample);t=time.perf_counter();e.decode_stream(s);lat.append((time.perf_counter()-t)*1000)
            text=s.result.text;assert isinstance(text,str) and text.strip();out.append(text)
    return out,float(np.percentile(lat,95))
def run(name):
    subprocess.run([sys.executable,"-u",str(ROOT/"android-lab"/ASSETS[name])],cwd=ROOT,check=True)
    root=ROOT/"android-lab/app/src/main/assets"/name;d,inv=verify(root,name)
    sample=moon_sample(d) if name=="moonshine" else None
    before,p95=replay(root,name,d,sample)
    with tempfile.TemporaryDirectory() as w:
        tmp=Path(w);pack=tmp/"research.zip";dest=tmp/"reopen";dest.mkdir()
        with zipfile.ZipFile(pack,"w",compression=zipfile.ZIP_STORED) as z:
            for n,p in sorted(inv.items()):z.write(p,n)
        with zipfile.ZipFile(pack) as z:
            seen=set()
            for i in z.infolist():
                p=PurePosixPath(i.filename)
                assert not p.is_absolute() and ".." not in p.parts and "\\" not in i.filename and i.filename not in seen and not stat.S_ISLNK(i.external_attr>>16) and not i.flag_bits&1
                assert i.filename in inv and i.file_size==inv[i.filename].stat().st_size
                seen.add(i.filename);out=dest/i.filename;out.parent.mkdir(parents=True,exist_ok=True)
                with z.open(i) as f,out.open("wb") as o:shutil.copyfileobj(f,o,1024*1024)
            assert seen==set(inv)
        dd,iv=verify(dest,name);assert dd==d and {n:sha(p) for n,p in inv.items()}=={n:sha(p) for n,p in iv.items()}
        after,rp95=replay(dest,name,dd,sample);assert len(before)==len(after)
        if name=="moonshine":
            assert before==after;diff=None
        else:
            assert all(a.shape==b.shape for a,b in zip(before,after))
            diff=max(float(np.max(np.abs(a-b))) for a,b in zip(before,after));assert diff<=1e-5
        print("REAL_MULTIFILE_PACK",json.dumps(dict(asset=name,source=d["source"],revision=d["revision"],pack_bytes=pack.stat().st_size,pack_sha256=sha(pack),files=len(inv),replay_cases=len(after),max_abs_diff=diff,transcript_equal=True if name=="moonshine" else None,original_cpu_p95_ms=p95,reopened_cpu_p95_ms=rp95,actual_model_verified=True,android_runtime_verified=False,redistribution_approved=False,release_eligible=False,apk_built=False,scope="Linux CPU actual model file roundtrip; short authored TTS or one public ASR sample or synthetic DNSMOS input; no audio/model distributed"),allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--asset",choices=ASSETS,required=True);run(p.parse_args().asset)
