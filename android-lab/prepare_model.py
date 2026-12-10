"""Build a model with provable tokenizer and ONNX channel correspondence."""
import hashlib,json,pathlib,shutil,tempfile,urllib.request
import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi,hf_hub_download,snapshot_download
api=HfApi(token=False)
src="Peacockery/hubert-base-phoneme-en"
rev="132c3327b3150dc081f14035e1d31adb6db5074a"
vocab=json.loads(pathlib.Path(hf_hub_download(src,"vocab.json",revision=rev,token=False)).read_text())
assert vocab["[PAD]"]==40 and sorted(vocab.values())==list(range(len(vocab))), "invalid tokenizer IDs"
cfg=json.loads(pathlib.Path(hf_hub_download(src,"config.json",revision=rev,token=False)).read_text())
# vocab.json is the base dictionary, not necessarily the complete tokenizer.
# The converter documents BOS/EOS in addition to the 39 phones, UNK and PAD.
# Reconstruct the full pinned tokenizer with Transformers, never assign IDs
# from guessed output positions or resize/truncate the acoustic head.
import subprocess,sys
subprocess.check_call([sys.executable,"-m","pip","install","transformers==4.56.2"])
from transformers import Wav2Vec2CTCTokenizer
base_vocab=dict(vocab)
tokenizer_folder=snapshot_download(src,revision=rev,allow_patterns=["vocab.json","tokenizer*","added_tokens.json","special_tokens_map.json","config.json"],token=False)
tokenizer=Wav2Vec2CTCTokenizer.from_pretrained(tokenizer_folder,local_files_only=True,unk_token="[UNK]",pad_token="[PAD]")
full_vocab=tokenizer.get_vocab()
phones="AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
assert all(full_vocab.get(k)==i for k,i in base_vocab.items()), "base tokenizer IDs changed"
assert set(base_vocab)==set(phones)|{"[UNK]","[PAD]"}, "unexpected base dictionary"
assert set(full_vocab)-set(base_vocab)=={"<s>","</s>"}, "unexpected added tokenizer entries"
assert tokenizer.pad_token_id==40 and tokenizer.unk_token_id==39
assert tokenizer.bos_token_id==full_vocab["<s>"] and tokenizer.eos_token_id==full_vocab["</s>"]
def vocabulary_for_head(head):
    assert head in (len(base_vocab),len(full_vocab)), f"unsupported acoustic head: {head}"
    extra={k:i for k,i in full_vocab.items() if i>=head}
    assert set(extra)<={"<s>","</s>"}, f"unexpected out-of-head tokens: {extra}"
    v={k:i for k,i in full_vocab.items() if i<head}
    assert sorted(v.values())==list(range(head)) and v.get("[PAD]")==40 and set(phones)<=set(v), "invalid acoustic head vocabulary"
    return v
vocab=vocabulary_for_head(cfg["vocab_size"])
print("TOKENIZER_METADATA",json.dumps({"config_head":cfg.get("vocab_size"),"config_pad":cfg.get("pad_token_id"),"tokenizer_pad":tokenizer.pad_token_id,"base_vocab":base_vocab,"full_vocab":full_vocab,"bos":tokenizer.bos_token_id,"eos":tokenizer.eos_token_id}),flush=True)
outdir=pathlib.Path("android-lab/app/src/main/assets/baseline")
outdir.mkdir(parents=True,exist_ok=True)
dest=outdir/"model.onnx"
def smoke(p):
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(p),sess_options=opts,providers=["CPUExecutionProvider"])
    inputs=sess.get_inputs();outputs=sess.get_outputs()
    print("ONNX_SIGNATURE",[(x.name,x.shape,x.type) for x in inputs],[(x.name,x.shape,x.type) for x in outputs],flush=True)
    assert len(inputs)==1 and inputs[0].type=="tensor(float)"
    out=next(x for x in outputs if x.name=="logits")
    layouts=[]; frames=[]; results=[]
    for n in (3200,16000,48000):
        rng=np.random.default_rng(n);x=rng.normal(size=(1,n)).astype("float32");x=(x-x.mean())/(x.std()+1e-7)
        y=sess.run([out.name],{inputs[0].name:x})[0]
        print("ONNX_ACTUAL_SHAPE",n,y.shape,"finite",bool(np.isfinite(y).all()),"vocab",len(vocab),flush=True)
        if y.ndim!=3 or y.shape[0]!=1 or not np.isfinite(y).all():raise ValueError("invalid float logits")
        # Expected temporal frames computed from the checkpoint conv geometry.
        t=n
        for k,s in zip(cfg["conv_kernel"],cfg["conv_stride"]):t=(t-k)//s+1
        if tuple(y.shape)==(1,t,len(vocab)):layout="BTC"
        elif tuple(y.shape)==(1,len(vocab),t):layout="BCT";y=y.transpose(0,2,1)
        else:raise ValueError(f"incompatible output {y.shape} expected {t} frames and {len(vocab)} channels")
        layouts.append(layout);frames.append(t);results.append((x,y))
    assert len(set(layouts))==1 and len(set(frames))==3
    return inputs[0].name,out.name,layouts[0],results
repo="ron-jo/hubert-base-phoneme-en-onnx"
expected="87d0debefeef6ebbc2b5e5bcdafeeebf171714c424abe517c66cedac198eba06"
source=repo;precision="INT8";modelrev=None
try:
    info=api.model_info(repo,files_metadata=True)
    assert info.card_data.to_dict().get("license")=="apache-2.0"
    sibling=next(s for s in info.siblings if s.rfilename=="hubert_phoneme_int8.onnx")
    assert sibling.lfs and sibling.lfs.sha256==expected and 100_000_000<sibling.size<150_000_000
    p=pathlib.Path(hf_hub_download(repo,sibling.rfilename,revision=info.sha,token=False))
    with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==expected
    inp,out,layout,_=smoke(p)
    shutil.copyfile(p,dest);modelrev=info.sha
except Exception as e:
    print("CONTROL_REJECTED",type(e).__name__,str(e)[:500],flush=True)
    # Do not invent channels or reinterpret mismatched vocabulary.
    # Export the pinned original checkpoint directly using its own tokenizer.
    import subprocess,sys
    subprocess.check_call([sys.executable,"-m","pip","install","torch==2.7.1","--index-url","https://download.pytorch.org/whl/cpu"])
    subprocess.check_call([sys.executable,"-m","pip","install","transformers==4.56.2","safetensors","onnx==1.17.0"])
    import torch,onnx
    from transformers import AutoModelForCTC
    from onnxruntime.quantization import quantize_dynamic,QuantType
    torch.set_num_threads(2)
    folder=snapshot_download(src,revision=rev,allow_patterns=["config.json","model.safetensors","vocab.json"],token=False)
    from safetensors import safe_open
    with safe_open(str(pathlib.Path(folder)/"model.safetensors"),framework="pt",device="cpu") as sf:
        w=sf.get_slice("lm_head.weight").get_shape()
        b=sf.get_slice("lm_head.bias").get_shape()
    assert len(w)==2 and b==[w[0]], "invalid checkpoint head tensors"
    vocab=vocabulary_for_head(w[0])
    print("CHECKPOINT_HEAD",w,"blank",vocab["[PAD]"],flush=True)
    net,loading=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True,trust_remote_code=False,vocab_size=w[0],pad_token_id=vocab["[PAD]"],output_loading_info=True)
    assert not loading["mismatched_keys"] and not any(k.startswith(("lm_head.","hubert.")) for k in loading["missing_keys"]), loading
    net=net.eval()
    assert net.lm_head.out_features==len(vocab)
    class Wrapper(torch.nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,x):return self.m(x).logits
    wrapper=Wrapper(net).eval()
    with tempfile.TemporaryDirectory() as tmp:
        raw=pathlib.Path(tmp)/"fp32.onnx"
        torch.onnx.export(wrapper,(torch.zeros(1,16000),),str(raw),input_names=["input_values"],output_names=["logits"],dynamic_axes={"input_values":{1:"samples"},"logits":{1:"frames"}},opset_version=17,dynamo=False)
        onnx.checker.check_model(str(raw))
        try:
            quantize_dynamic(str(raw),str(dest),weight_type=QuantType.QInt8,op_types_to_quantize=["MatMul","Gemm"])
            inp,out,layout,pairs=smoke(dest)
            mismatches=total=0
            with torch.inference_mode():
                for x,y in pairs:
                    gold=wrapper(torch.from_numpy(x)).numpy()
                    assert gold.shape==y.shape
                    mismatches+=int((gold.argmax(-1)!=y.argmax(-1)).sum());total+=gold.shape[1]
            print("INT8_PARITY",mismatches,total,flush=True)
            if mismatches/max(1,total)>.15:raise ValueError("INT8 parity rejected")
        except Exception as q:
            print("INT8_FALLBACK_FP32",type(q).__name__,str(q)[:300],flush=True)
            shutil.copyfile(raw,dest);inp,out,layout,pairs=smoke(dest);precision="FP32"
            with torch.inference_mode():
                for x,y in pairs:assert np.max(np.abs(wrapper(torch.from_numpy(x)).numpy()-y))<.05
    source=src;modelrev=rev
assert dest.is_file() and 0<dest.stat().st_size<=600*1024*1024
with dest.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
m=dict(source=source,revision=modelrev,original_source=src,original_revision=rev,sha256=digest,bytes=dest.stat().st_size,sample_rate=16000,normalize=True,channels=len(vocab),blank=vocab["[PAD]"],vocab=vocab,input=inp,output=out,layout=layout,precision=precision,experimental=True,release_approved=False,license="Apache-2.0",scope="research control only; no diagnosis approval; synthetic input smoke tests, not pronunciation accuracy")
(outdir/"manifest.json").write_text(json.dumps(m,indent=2))
(outdir/"NOTICE.txt").write_text(f"Control model: {source}, revision {modelrev}. HuBERT base Meta; phoneme fine-tune Peacockery. ONNX conversion by ron-jo if selected. Research only. https://huggingface.co/{source}\n")
with urllib.request.urlopen("https://www.apache.org/licenses/LICENSE-2.0.txt",timeout=30) as r:(outdir/"LICENSE.txt").write_bytes(r.read())
print("ONNX_CONTROL_VERIFIED",json.dumps({k:v for k,v in m.items() if k!="vocab"}),flush=True)
