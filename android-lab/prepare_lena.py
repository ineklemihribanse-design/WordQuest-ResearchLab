"""Package the exact FP32 Kokoro files used by Lena's previous benchmark."""
import hashlib,json,pathlib,shutil
import numpy as np
from huggingface_hub import HfApi,hf_hub_download,snapshot_download
from pathlib import Path
import sherpa_onnx as sherpa
api=HfApi(token=False)
repo="csukuangfj/kokoro-multi-lang-v1_0";rev="f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b"
aux="csukuangfj/kokoro-int8-multi-lang-v1_0";arev="2a360693d79b88b49b88e29aec2b53577f41f206"
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
for r,v in ((repo,rev),(aux,arev)):
    info=api.model_info(r,revision=v,files_metadata=True);assert info.sha==v and not info.private and not info.gated
root=Path(snapshot_download(aux,revision=arev,allow_patterns=["voices.bin","tokens.txt","lexicon-us-en.txt","lexicon-gb-en.txt","espeak-ng-data/**","LICENSE"],token=False))
model=Path(hf_hub_download(repo,"model.onnx",revision=rev,token=False))
expected={model:"b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11",root/"voices.bin":"1c5a5b983d3d50d8586d437a51f3faa2da7919ce76a013c081e65671a3447c29",root/"tokens.txt":"6ebb6bb288f20f3ae8d004d3c2ca27697da27c037d75e81a60e2a6a663f95425",root/"lexicon-us-en.txt":"7daaab53a181be9885b853a8582bf1838186317e5dadacbcef9c426d6fa0da14",root/"lexicon-gb-en.txt":"c4cbb37316f62210dff52718a7afcaae24f50c032cc75ab47ae67b831d1049e7"}
for p,h in expected.items():assert digest(p)==h,p.name
assert model.stat().st_size==325560556
out=Path("android-lab/app/src/main/assets/lena");out.mkdir(parents=True,exist_ok=True)
shutil.copyfile(model,out/"model.onnx")
for n in ("voices.bin","tokens.txt","lexicon-us-en.txt","lexicon-gb-en.txt","LICENSE"):shutil.copyfile(root/n,out/n)
shutil.copytree(root/"espeak-ng-data",out/"espeak-ng-data",dirs_exist_ok=True)
shutil.copyfile(hf_hub_download(repo,"LICENSE",revision=rev,token=False),out/"MODEL-LICENSE.txt")
assert "Apache" in (out/"MODEL-LICENSE.txt").read_text()
(out/"NOTICE.txt").write_text(f"Kokoro by hexgrad; Sherpa conversion by csukuangfj. Model: https://huggingface.co/{repo}/tree/{rev}\nVoice/frontend assets: https://huggingface.co/{aux}/tree/{arev}\nSherpa runtime: https://github.com/k2-fsa/sherpa-onnx/tree/v1.13.2\nSee packaged license files and upstream source. Research-only test; no product approval.\n")
for voice,accent,sid in (("Nicole","us",6),("Emma","gb",21)):
    k=sherpa.OfflineTtsKokoroModelConfig(model=str(out/"model.onnx"),voices=str(out/"voices.bin"),tokens=str(out/"tokens.txt"),data_dir=str(out/"espeak-ng-data"),lexicon=str(out/("lexicon-"+accent+"-en.txt")))
    cfg=sherpa.OfflineTtsConfig(model=sherpa.OfflineTtsModelConfig(kokoro=k,num_threads=2,provider="cpu",debug=False),max_num_sentences=1)
    assert cfg.validate();e=sherpa.OfflineTts(cfg);a=e.generate("Ship. Sheep. Three. Tree.",sid=sid,speed=1.0)
    x=np.asarray(a.samples);assert a.sample_rate==24000 and x.size>100 and np.isfinite(x).all() and np.mean(x*x)>1e-10
    print("LENA_CPU_SMOKE",voice,x.size,flush=True);del e
files={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in out.rglob("*") if p.is_file() and p.name!="manifest.json"}
assert sum(x["bytes"] for x in files.values())<500*1024**2
(out/"manifest.json").write_text(json.dumps(dict(source=repo,revision=rev,aux_revision=arev,files=files,release_approved=False),indent=2))
