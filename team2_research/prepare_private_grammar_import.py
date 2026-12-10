"""Download exact verified private candidate, add tokenizer/ORT fixtures, append ZIP
only to the same private owner repository. No public artifact or row/audio export."""
import hashlib,json,pathlib,tempfile,zipfile,os,logging,contextlib
import numpy as np,onnxruntime as ort
from tokenizers import Tokenizer
from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd
TARGET="ineklemihribanse-design/SpeechLab-Data"
REV="8ef006dd9947b63c458c68d3500012bf4f5b4dd1"
PREFIX="team2_public_sources/v7/grammar-research/48562361223-1/mobile_candidate"
DEST="team2_public_sources/v7/grammar-research/48562361223-1/mobile-import/GrammarLab-V7-PRIVATE.zip"
NAMES=["sentence_mixed_int8.onnx","config.json","tokenizer.json","vocab.json","merges.txt","LAPSUS_ATTRIBUTION.md","LAPSUS_README.md"]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def run(work):
    token=os.environ.pop("HF_TOKEN","").strip();assert token
    api=HfApi(token=token);info=api.dataset_info(TARGET,revision=REV,files_metadata=True);assert info.private and info.sha==REV
    specs={s.rfilename:s for s in info.siblings}
    def get(n):
        name=PREFIX+"/"+n;s=specs[name];assert 0<s.size<=300*1024**2
        p=pathlib.Path(hf_hub_download(TARGET,name,repo_type="dataset",revision=REV,token=token,cache_dir=work/"cache"))
        assert p.stat().st_size==s.size
        if s.lfs:assert sha(p)==s.lfs.sha256
        else:
            b=p.read_bytes();assert hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()==s.blob_id
        return p
    paths={n:get(n) for n in NAMES+["manifest.json"]}
    m=json.loads(paths["manifest.json"].read_text());q=m["exports"]["mixed"]
    assert m["schema"]==2 and m["kind"]=="mobile_candidate" and m["release_eligible"] is False and q["quality_gate_pass"] and q["variant"]=="all_channel" and abs(q["threshold"]-.43)<1e-6
    assert set(m["files"])==set(NAMES)
    for n in NAMES:assert paths[n].stat().st_size==m["files"][n]["bytes"] and sha(paths[n])==m["files"][n]["sha256"]
    tok=Tokenizer.from_file(str(paths["tokenizer.json"]))
    so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
    s=ort.InferenceSession(str(paths[NAMES[0]]),sess_options=so,providers=["CPUExecutionProvider"])
    assert {x.name for x in s.get_inputs()}=={"input_ids","attention_mask"} and {x.name for x in s.get_outputs()}=={"logits"}
    texts=["I went to school yesterday.","I don't know.","She has two books.","  We   are ready.  ","Can you help me?","I have 123 apples.","a\nb\tc","HELLO, WORLD!","I'm studying English.","He go to school.","This is a test... isn't it?","We will not go.","I   am here.","They've finished.","One\t two\r\n three."]
    fixtures=[]
    for text in texts:
        ids=tok.encode(text.casefold().strip()).ids;assert 2<=len(ids)<=96 and ids[0]==0 and ids[-1]==2
        x=np.asarray([ids],np.int64);y=np.asarray(s.run(["logits"],dict(input_ids=x,attention_mask=np.ones_like(x)))[0])
        assert y.shape==(1,) and np.isfinite(y).all()
        p=float(1/(1+np.exp(-np.clip(y.item(),-80,80))))
        fixtures.append(dict(text=text,ids=ids,probability=p))
    f=work/"fixtures.json";f.write_text(json.dumps(dict(fixtures=fixtures),allow_nan=False));paths[f.name]=f
    p=work/"pack.json";p.write_text(json.dumps(dict(private_revision=REV,manifest_sha256=sha(paths["manifest.json"]),fixtures_sha256=sha(f),scope="owner private research only"),indent=2));paths[p.name]=p
    out=work/"GrammarLab-V7-PRIVATE.zip"
    with zipfile.ZipFile(out,"w",zipfile.ZIP_STORED) as z:
        for n,p in paths.items():z.write(p,n)
    head=api.dataset_info(TARGET,files_metadata=True);assert head.private
    existing={s.rfilename:s for s in head.siblings}
    if DEST in existing:assert existing[DEST].size==out.stat().st_size and existing[DEST].lfs.sha256==sha(out)
    else:api.create_commit(repo_id=TARGET,repo_type="dataset",operations=[CommitOperationAdd(path_in_repo=DEST,path_or_fileobj=str(out))],commit_message="Append verified private GrammarLab Android import ZIP",parent_commit=head.sha)
    new=api.dataset_info(TARGET,files_metadata=True);assert new.private
    remote=next(s for s in new.siblings if s.rfilename==DEST);assert remote.size==out.stat().st_size and remote.lfs.sha256==sha(out)
    return dict(status="PRIVATE_GRAMMAR_IMPORT_VERIFIED",revision=new.sha,bytes=out.stat().st_size,sha256=sha(out),fixtures=len(fixtures),release_approved=False)
if __name__=="__main__":
    logging.disable(logging.CRITICAL)
    try:
        with tempfile.TemporaryDirectory() as w,open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):result=run(pathlib.Path(w))
    except Exception as e:
        print(json.dumps(dict(status="FAILED_REDACTED",error_type=type(e).__name__)),flush=True);raise SystemExit(1)
    print(json.dumps(result),flush=True)
