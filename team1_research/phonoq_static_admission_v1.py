"""Static admission audit, never imports or executes downloaded model code."""
import ast,hashlib,json
from pathlib import Path
from huggingface_hub import hf_hub_download,model_info
MODEL="abnerh/phonoq-2.0-english"
REV="1f106640a00bbaa935d9c7f9115016f5c8d4d7f2"
FILES=("configuration_phonoq.py","modeling_phonoq.py","wav2vec_phonoq_finetune_conf.py","config.json","README.md")
def main():
    info=model_info(MODEL,revision=REV,token=False)
    assert info.sha==REV and not info.private and not info.gated
    assert info.card_data and info.card_data.to_dict().get("license")=="mit"
    out=[]
    for name in FILES:
        p=Path(hf_hub_download(MODEL,name,revision=REV,token=False))
        assert 0<p.stat().st_size<=200000
        data=p.read_bytes();r=dict(file=name,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        if name.endswith(".py"):
            t=ast.parse(data.decode("utf-8"));imports=[];calls=[]
            for n in ast.walk(t):
                if isinstance(n,ast.Import):imports.extend(x.name for x in n.names)
                if isinstance(n,ast.ImportFrom):imports.append("."*n.level+(n.module or ""))
                if isinstance(n,ast.Call):
                    fn=ast.unparse(n.func)
                    if any(k in fn.lower() for k in ("exec","eval","__import__","subprocess","system","socket","urlopen","requests","from_pretrained","torch.load","pickle","open","write","download","import_module")):calls.append(dict(line=n.lineno,call=fn))
            r.update(imports=sorted(set(imports)),review_calls=calls)
        elif name=="config.json":
            c=json.loads(data);r.update(model_type=c.get("model_type"),auto_map=c.get("auto_map"),architectures=c.get("architectures"))
        out.append(r)
    print("PHONOQ_STATIC_AUDIT",json.dumps(dict(revision=REV,card_license="mit",files=out,custom_code_executed=False,weights_downloaded=False,manual_review_required=True,admitted=False),allow_nan=False),flush=True)
if __name__=="__main__":main()
