"""Pinned Silero model from Team2's verified recurrent ABI experiment."""
import hashlib,json,pathlib,urllib.request
import numpy as np,onnxruntime as ort
rev="446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4"
base="https://raw.githubusercontent.com/snakers4/silero-vad/"+rev+"/"
out=pathlib.Path("android-lab/app/src/main/assets/silero");out.mkdir(parents=True,exist_ok=True)
def get(name,size,blob,dst):
    with urllib.request.urlopen(base+name,timeout=60) as r:b=r.read(size+1)
    assert len(b)==size and hashlib.sha1(("blob "+str(size)+"\0").encode()+b).hexdigest()==blob
    (out/dst).write_bytes(b);return b
lic=get("LICENSE",1075,"0bf5e90cac691b999d4a35044f97167d7bbbf0b9","LICENSE.txt");assert b"MIT License" in lic
b=get("src/silero_vad/data/silero_vad.onnx",2204103,"f3aa68d990e039c19832edc9c04f79e473bf71b3","model.onnx")
sha=hashlib.sha256(b).hexdigest();assert sha=="f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
s=ort.InferenceSession(str(out/"model.onnx"),sess_options=so,providers=["CPUExecutionProvider"])
assert {i.name for i in s.get_inputs()}=={"input","state","sr"} and {i.name for i in s.get_outputs()}=={"output","stateN"}
def replay(a):
    state=np.zeros((2,1,128),np.float32);context=np.zeros((1,64),np.float32);p=[]
    for i in range(0,len(a),512):
        x=np.concatenate([context,a[i:i+512].reshape(1,512)],axis=1)
        y,state=s.run(["output","stateN"],dict(input=x,state=state,sr=np.array(16000,dtype=np.int64)))
        assert y.shape==(1,1) and state.shape==(2,1,128) and np.isfinite(state).all() and 0<=y.item()<=1
        p.append(y.item());context=x[:,-64:].copy()
    return p
rng=np.random.default_rng(762);a=rng.normal(0,.03,512*12).astype(np.float32)
assert np.allclose(replay(a),replay(a),atol=1e-7,rtol=0)
(out/"manifest.json").write_text(json.dumps(dict(source="snakers4/silero-vad",revision=rev,sha256=sha,bytes=len(b),license="MIT",scope="recurrent ABI smoke, no labelled VAD accuracy",release_approved=False),indent=2))
(out/"NOTICE.txt").write_text("Silero VAD, MIT License; pinned source https://github.com/snakers4/silero-vad/tree/"+rev+"\nSee LICENSE.txt.\n")
print("SILERO_MODEL_STATE_REPLAY_OK",sha,flush=True)
