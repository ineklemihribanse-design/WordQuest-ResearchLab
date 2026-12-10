"""Pinned Team2 Moonshine v1 tiny INT8, real sample smoke, no test audio packaged."""
import hashlib,json,shutil,pathlib
import numpy as np,soundfile as sf
from huggingface_hub import HfApi,hf_hub_download
import sherpa_onnx as so
repo="csukuangfj/sherpa-onnx-moonshine-tiny-en-int8";rev="bf2b762c076d8ea61e2af0b3851c9564fb77552e"
names=["preprocess.onnx","encode.int8.onnx","uncached_decode.int8.onnx","cached_decode.int8.onnx","tokens.txt"]
m=HfApi(token=False).model_info(repo,revision=rev,files_metadata=True);assert m.sha==rev and not m.private and not m.gated
spec={s.rfilename:s for s in m.siblings}
def get(n):
    s=spec[n];assert 0<s.size<=100*1024**2
    p=pathlib.Path(hf_hub_download(repo,n,revision=rev,token=False));assert p.stat().st_size==s.size
    b=p.read_bytes()
    if s.lfs:assert hashlib.sha256(b).hexdigest()==s.lfs.sha256
    else:assert hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()==s.blob_id
    return p
license=get("LICENSE");assert "Permission is hereby granted" in license.read_text()
assert sum(spec[n].size for n in names)<150*1024**2
out=pathlib.Path("android-lab/app/src/main/assets/moonshine");out.mkdir(parents=True,exist_ok=True)
for n in names:shutil.copyfile(get(n),out/n)
shutil.copyfile(license,out/"LICENSE.txt")
(out/"NOTICE.txt").write_text("Moonshine by Useful Sensors; Sherpa conversion by csukuangfj. MIT license, see LICENSE.txt. https://huggingface.co/"+repo+"/tree/"+rev+"\n")
r=so.OfflineRecognizer.from_moonshine(preprocessor=str(out/names[0]),encoder=str(out/names[1]),uncached_decoder=str(out/names[2]),cached_decoder=str(out/names[3]),tokens=str(out/names[4]),num_threads=2,provider="cpu")
x,sr=sf.read(get("test_wavs/0.wav"),dtype="float32");assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
s=r.create_stream();s.accept_waveform(sr,x);r.decode_stream(s);text=s.result.text
assert isinstance(text,str) and len(text.strip())>0
print("MOONSHINE_REAL_AUDIO_SMOKE",len(text.split()),"words",flush=True)
files={}
for n in names:
    p=out/n
    with p.open("rb") as f:files[n]=dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(f,"sha256").hexdigest())
(out/"manifest.json").write_text(json.dumps(dict(source=repo,revision=rev,files=files,release_approved=False,scope="Team2 Moonshine tiny INT8 real audio smoke"),indent=2))
