"""Local-only exporter for the actual Team1 WavLM LoRA/last6 frame classifier.
Requires the original research safetensors file and exact pinned base model.
No public upload or redistribution. No CTC blank is invented.
"""
import argparse,hashlib,json,pathlib,zipfile,tempfile
import numpy as np
import torch
from torch import nn
from transformers import AutoModel
from safetensors import safe_open
from safetensors.torch import load_file
import onnxruntime as ort
from huggingface_hub import HfApi

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def run(checkpoint,out):
    with safe_open(str(checkpoint),framework="pt",device="cpu") as f:meta=f.metadata()
    assert meta and meta["research_only"]=="true" and meta["release_approved"]=="false"
    repo="microsoft/wavlm-base-plus";revision="4c66d4806a428f2e922ccfa1a962776e232d487b"
    assert meta["base"]==repo and meta["revision"]==revision
    inv=json.loads(meta["inventory"]);assert len(inv)==39 and len(set(inv))==39
    assert all(isinstance(x,str) and x and not x.startswith(("[","<")) for x in inv)
    # Refuse arbitrary pickle, unpinned conversion, incomplete weights or incorrect head.
    model=AutoModel.from_pretrained(repo,revision=revision,trust_remote_code=False,use_safetensors=True).eval()
    assert len(model.encoder.layers)==12
    tensors=load_file(str(checkpoint),device="cpu");used=set()
    def take(k):
        assert k in tensors and k not in used,k
        used.add(k);v=tensors[k];assert torch.isfinite(v).all(),k;return v
    with torch.no_grad():
        if meta["depth"]=="lora12":
            rank=int(meta["rank"]);assert rank in (8,16,32)
            for i,layer in enumerate(model.encoder.layers):
                for name in ("q_proj","v_proj"):
                    mod=getattr(layer.attention,name);prefix=f"encoder.encoder.layers.{i}.attention.{name}.parametrizations.weight.0."
                    a,b=take(prefix+"A"),take(prefix+"B")
                    assert a.shape==(rank,mod.weight.shape[1]) and b.shape==(mod.weight.shape[0],rank)
                    mod.weight.add_((b@a)*2)
        elif meta["depth"]=="last6":
            for name,p in model.named_parameters():
                if name.startswith(tuple(f"encoder.layers.{i}." for i in range(6,12))):
                    v=take("encoder."+name);assert p.shape==v.shape;p.copy_(v)
        else:raise ValueError("unsupported depth")
        head=nn.Linear(model.config.hidden_size,39)
        for name,p in head.named_parameters():
            v=take("head."+name);assert p.shape==v.shape;p.copy_(v)
    assert used==set(tensors),"unexpected checkpoint tensors"
    class Wrapped(nn.Module):
        def __init__(self):super().__init__();self.encoder=model;self.head=head
        def forward(self,x):return self.head(self.encoder(x).last_hidden_state)
    wrapper=Wrapped().eval()
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"model.onnx"
        torch.onnx.export(wrapper,(torch.zeros(1,16000),),str(p),input_names=["input_values"],output_names=["logits"],dynamic_axes={"input_values":{1:"samples"},"logits":{1:"frames"}},opset_version=17,dynamo=False)
        s=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"])
        with torch.inference_mode():
            for n in (3200,16000,48000):
                x=np.random.default_rng(n).normal(size=(1,n)).astype("float32")
                x=(x-x.mean())/max(float(x.std()),1e-5)
                actual=s.run(["logits"],{"input_values":x})[0];gold=wrapper(torch.from_numpy(x)).numpy()
                assert actual.shape==gold.shape==(1,(n-400)//320+1,39)
                assert np.isfinite(actual).all() and np.max(np.abs(actual-gold))<.05
                assert np.mean(actual.argmax(-1)==gold.argmax(-1))>=.99
        assert 0<p.stat().st_size<=600*1024*1024
        manifest=dict(source="Team1 WavLM "+meta["experiment"],revision=revision,checkpoint_sha256=sha(checkpoint),sha256=sha(p),bytes=p.stat().st_size,sample_rate=16000,normalize=True,normalization="std_floor_1e-5",kind="frame_classifier",channels=39,blank=-1,vocab={v:i for i,v in enumerate(inv)},input="input_values",output="logits",layout="BTC",release_approved=False,experimental=True,scope="local research only, 39 supervised frame classes, no CTC transcript or diagnosis")
        with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_STORED) as z:
            z.write(p,"model.onnx");z.writestr("manifest.json",json.dumps(manifest,indent=2));z.writestr("NOTICE.txt","Local research only. Original Team1 training conditions and upstream model/data terms apply; do not redistribute. No release approval.")
        print("LOCAL_FRAME_PACK_VERIFIED",out,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint",type=pathlib.Path);p.add_argument("output_zip",type=pathlib.Path);p.add_argument("--confirm-local-research",action="store_true");a=p.parse_args()
    if not a.confirm_local_research:raise SystemExit("Confirm local research use; verify applicable rights before export.")
    run(a.checkpoint,a.output_zip)
