"""Exact DNSMOS P.835 model used by team2_research/v7_dnsmos_quality.py."""
import hashlib,json,pathlib,urllib.request
import numpy as np
import onnxruntime as ort
rev="785ab12275d5cf9341c5e946b0eee9f8825ece3b"
base="https://raw.githubusercontent.com/microsoft/DNS-Challenge/"+rev+"/"
def fetch(name,sha,size):
    with urllib.request.urlopen(base+name,timeout=60) as r:b=r.read(size+1)
    assert len(b)==size and hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()==sha
    return b
lic=fetch("LICENSE","085c3ca0c4920beedbf179f7987e705aec84115b",19047)
assert b"Creative Commons" in lic and b"Attribution 4.0" in lic
raw=fetch("DNSMOS/DNSMOS/sig_bak_ovr.onnx","814b8dc6dafa729c0b821a64bef2e7156dc0c01a",1157965)
s=ort.InferenceSession(raw,providers=["CPUExecutionProvider"])
assert len(s.get_inputs())==1
inp=s.get_inputs()[0].name
rng=np.random.default_rng(762)
y=np.asarray(s.run(None,{inp:rng.normal(0,.05,(1,144160)).astype("float32")})[0])
assert y.shape in ((1,3),(3,)) and np.isfinite(y).all()
out=pathlib.Path("android-lab/app/src/main/assets/dnsmos");out.mkdir(parents=True,exist_ok=True)
(out/"model.onnx").write_bytes(raw);(out/"LICENSE.txt").write_bytes(lic)
(out/"manifest.json").write_text(json.dumps(dict(source="microsoft/DNS-Challenge",revision=rev,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),input=inp,release_approved=False),indent=2))
(out/"NOTICE.txt").write_text("Microsoft DNS Challenge DNSMOS P.835. Pinned source "+base+"; see upstream LICENSE. Research estimator, not human MOS.\n")
print("DNSMOS_VERIFIED",y.tolist(),flush=True)
