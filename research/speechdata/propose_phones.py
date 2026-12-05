"""SpeechData V0.6: offline independent CTC model proposals.
Uses locally authorized ONNX checkpoints; no downloads, no private audio logs.
Greedy predictions are review suggestions, not gold labels or diagnostics.
"""
import argparse, hashlib, json, pathlib, re, sys, unittest, wave
from source_registry import require, valid_id
from annotation_queue import build_queue

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def decode(logits, labels, blank, excluded):
    import numpy as np
    require(logits.ndim==2 and 0<len(logits)<=1000 and logits.shape[1]==len(labels),"invalid output shape")
    require(np.isfinite(logits).all(),"nonfinite output")
    previous=None;phones=[]
    for v in np.argmax(logits,axis=1):
        v=int(v)
        if v!=previous and v!=blank and v not in excluded:
            if labels[v] is None:return None
            phones.append(labels[v])
        previous=v
    return phones if 0<len(phones)<=160 else None

def load_specs(specs,root):
    import onnxruntime as ort
    require(isinstance(specs,list) and len(specs)==2,"two independent checkpoints required")
    root=root.resolve(strict=True);out=[];seen=set();names=set();families=set()
    for s in specs:
        name=s.get("model_id");family=s.get("model_family")
        require(valid_id(name) and name not in names and valid_id(family) and family not in families,"distinct models and families required")
        names.add(name);families.add(family)
        rel=pathlib.Path(s["file"]);require(not rel.is_absolute() and ".." not in rel.parts,"invalid checkpoint path")
        p=(root/rel).resolve(strict=True);require(p.is_relative_to(root) and p.is_file(),"model outside private root")
        sha=digest(p);require(sha==s.get("sha256") and sha not in seen,"checkpoint mismatch");seen.add(sha)
        labels=s["labels"];blank=s["blank"];excluded=s.get("excluded",[])
        require(isinstance(labels,list) and 2<=len(labels)<=512 and type(blank) is int and 0<=blank<len(labels),"invalid vocabulary")
        require(all(v is None or isinstance(v,str) and 0<len(v)<=24 and not any(c.isspace() for c in v) for v in labels),"invalid token")
        require(isinstance(excluded,list) and len(set(excluded))==len(excluded) and all(type(v) is int and 0<=v<len(labels) and v!=blank for v in excluded),"invalid excluded channel")
        require(labels[blank] is None and all(labels[v] is None for v in excluded),"blank/separator tokens must not map to phones")
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        session=ort.InferenceSession(str(p),sess_options=opts,providers=["CPUExecutionProvider"])
        out.append((s,session))
    return out

def propose(segments,references,models,root):
    import numpy as np
    refs={r["segment_id"]:r for r in references}
    require(len(refs)==len(references) and set(refs)=={s["segment_id"] for s in segments},"reference mismatch")
    root=root.resolve(strict=True);results=[]
    for s in segments:
        k=s["segment_id"];r=refs[k]
        require(r.get("segment_sha256")==s["sha256"],"reference/audio mismatch")
        require(s.get("annotation_status")=="unverified" and s.get("quality",{}).get("status")=="review","invalid segment state")
        rel=pathlib.Path(s["audio_path"]);require(not rel.is_absolute() and ".." not in rel.parts,"unsafe audio path")
        p=(root/rel).resolve(strict=True);require(p.is_relative_to(root) and digest(p)==s["sha256"],"audio integrity mismatch")
        with wave.open(str(p),"rb") as f:
            require(f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==16000 and 5600<=f.getnframes()<=128000,"unsupported audio")
            x=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
        hypotheses=[]
        for spec,session in models:
            phones=None
            if np.var(x)>1e-9:
                # Supported contract: normalized 16-kHz Wav2Vec2 CTC input.
                inp=((x-x.mean())/np.sqrt(x.var()+1e-7)).astype(np.float32)[None,:]
                feed={}
                for v in session.get_inputs():
                    if v.name=="input_values" and v.type=="tensor(float)":feed[v.name]=inp
                    elif v.name=="attention_mask" and v.type in ("tensor(int32)","tensor(int64)"):
                        feed[v.name]=np.ones(inp.shape,dtype=np.int32 if v.type=="tensor(int32)" else np.int64)
                    else:raise ValueError("unsupported input")
                require("input_values" in feed,"missing input values")
                result=session.run([spec["output_name"]],feed)[0]
                require(result.ndim==3 and result.shape[0]==1,"unexpected output")
                phones=decode(result[0],spec["labels"],spec["blank"],set(spec.get("excluded",[])))
            hypotheses.append(dict(model_id=spec["model_id"],model_sha256=spec["sha256"],status="decoded" if phones else "abstain",phones=phones))
        results.append(dict(segment_id=k,segment_sha256=s["sha256"],reference_phones=r["reference_phones"],hypotheses=hypotheses))
    # Enforce existing queue contract before returning results.
    build_queue(segments,results)
    return results
class Tests(unittest.TestCase):
    def test_decode(self):
        import numpy as np
        logits=np.eye(5)[[1,1,0,1,2,2,3,2]]
        self.assertEqual(decode(logits,[None,"θ","t",None,None],0,{3}),["θ","θ","t","t"])
        self.assertIsNone(decode(np.eye(5)[[1,4]],[None,"θ","t",None,None],0,{3}))
        with self.assertRaises(ValueError):decode(np.array([[float("nan")]*5]),[None,"θ","t",None,None],0,{3})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    for k in ("segments","references","models","model-root","audio-root","output"):p.add_argument("--"+k,type=pathlib.Path)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not all((a.segments,a.references,a.models,a.model_root,a.audio_root,a.output)):p.error("private input paths required")
    try:
        read=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        models=load_specs(json.loads(a.models.read_text()),a.model_root)
        rows=propose(read(a.segments),read(a.references),models,a.audio_root)
        with a.output.open("x",encoding="utf8") as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    except Exception:raise SystemExit("Offline phoneme proposal rejected; no private content logged.")
