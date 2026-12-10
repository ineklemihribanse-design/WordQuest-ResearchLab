"""Package the exact frozen Team2 V7 Smart Turn v3.2 benchmark model and frontend."""
import hashlib,json,pathlib,shutil
import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi,hf_hub_download
from transformers import WhisperFeatureExtractor
repo="pipecat-ai/smart-turn-v3"
rev="f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
info=HfApi(token=False).model_info(repo,revision=rev,files_metadata=True)
assert info.card_data.to_dict().get("license")=="bsd-2-clause"
assert not info.private and not info.gated
f=next(x for x in info.siblings if x.rfilename=="smart-turn-v3.2-cpu.onnx")
assert f.lfs and 0<f.size<50*1024**2
p=pathlib.Path(hf_hub_download(repo,f.rfilename,revision=rev,token=False))
def digest(p):
    with p.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
assert p.stat().st_size==f.size and digest(p)==f.lfs.sha256
out=pathlib.Path("android-lab/app/src/main/assets/smartturn");out.mkdir(parents=True,exist_ok=True)
shutil.copyfile(p,out/"model.onnx")
fe=WhisperFeatureExtractor(chunk_length=8)
mel=np.asarray(fe.mel_filters,dtype="<f4")
assert mel.shape==(201,80)
mel.tofile(out/"mel.f32")
# Known synthetic PCM fixture tests the Java feature frontend, not model accuracy.
fixture=pathlib.Path("android-lab/build/turn-fixture");fixture.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(178)
pcm=rng.integers(-15000,15000,27017,dtype=np.int16)
pcm.astype("<i2").tofile(fixture/"pcm.i16")
x=np.pad(pcm.astype(np.float32)/32768,(128000-len(pcm),0))
z=fe(x,sampling_rate=16000,return_tensors="np",padding="max_length",max_length=128000,truncation=True,do_normalize=True).input_features.astype("<f4")
assert z.shape==(1,80,800) and np.isfinite(z).all()
z.tofile(fixture/"expected.f32")
s=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"])
assert [i.name for i in s.get_inputs()]==["input_features"]
v=np.asarray(s.run(None,{"input_features":z})[0])
assert v.size==1 and np.isfinite(v).all() and 0<=v.item()<=1
(out/"manifest.json").write_text(json.dumps(dict(source=repo,revision=rev,sha256=digest(p),bytes=f.size,license="BSD-2-Clause",scope="frozen binary endpoint model, research only",calibration=dict(threshold=.67,source_run=48549511831,dev_records=1948,dev_balanced_accuracy=.9713070383040181,dev_false_complete=.03458799593082401,scope="training-pool source holdout, no independent test"),release_approved=False),indent=2))
names={i.rfilename for i in info.siblings}
for name in ("README.md","LICENSE","LICENSE.txt","LICENSE.md"):
    if name in names:shutil.copyfile(hf_hub_download(repo,name,revision=rev,token=False),out/name)
# Preserve the upstream license and attribution. If model repository only
# declares the license, attach the exact source model card and link.
assert (out/"README.md").is_file()
(out/"NOTICE.txt").write_text(f"Pipecat Smart Turn v3.2, BSD-2-Clause; pinned source: https://huggingface.co/{repo}/tree/{rev}\nSee upstream README and license materials.\n")
print("SMART_TURN_VERIFIED",v.item(),digest(p),flush=True)
