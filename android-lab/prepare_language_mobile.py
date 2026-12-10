"""Portable V7 models trained on the previously audited public cohorts.
New hashed frontend; no claim of equivalence to E5 or RoBERTa. No raw rows packaged.
"""
import hashlib,json,pathlib,sys,tempfile,collections,subprocess,base64,unicodedata
import numpy as np,pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from huggingface_hub import HfApi
sys.path.insert(0,"team2_research")
from v7_massive_official import get
from v7_source_intake import checked,license_of
DIM=8192
def vec(s):
    a=bytearray(b" ")
    for c in s.encode("utf-8")[:2048]:
        if 65<=c<=90:c+=32
        if c in (9,10,13):c=32
        if c==32 and a[-1]==32:continue
        a.append(c)
    if a[-1]!=32:a.append(32)
    ct=collections.Counter()
    for k in range(2,6):
        for i in range(len(a)-k+1):
            h=0x811c9dc5
            for c in a[i:i+k]:h=((h^c)*0x01000193)&0xffffffff
            ct[h&(DIM-1)]+=1
    ix=sorted(ct);v=np.array([1+np.log(ct[i]) for i in ix],np.float32);n=np.linalg.norm(v)
    if n>0:v/=n
    return ix,v
def matrix(items):
    ids=[];values=[];ptr=[0]
    for s in items:
        i,v=vec(s);ids.extend(i);values.extend(v);ptr.append(len(ids))
    return csr_matrix((np.asarray(values,dtype=np.float32),np.asarray(ids,dtype=np.int32),np.asarray(ptr,dtype=np.int32)),shape=(len(ptr)-1,DIM))
def parity(work):
    samples=["Hello there!","HELLO\t there!","Türkçe İngilizce İ I ı ş","I don't know.","A\nB", "é🙂", "x"*2050,""]
    f=work/"fixture.txt";f.write_text("\n".join(base64.b64encode(s.encode()).decode() for s in samples)+"\n")
    out=work/"features.txt"
    subprocess.run(["java","-cp","/tmp/speechlab-tests","com.wordquest.speechlab.research.LanguageCoreTest",str(f),str(out)],check=True)
    lines=out.read_text().splitlines();assert len(lines)==len(samples)
    for s,line in zip(samples,lines):
        ix,v=vec(s);pairs=[p.split(":") for p in line.split(",") if p]
        assert [int(p[0]) for p in pairs]==ix
        assert np.allclose([float(p[1]) for p in pairs],v,rtol=1e-6,atol=1e-7)
    print("LANGUAGE_JAVA_PYTHON_FEATURE_PARITY",len(samples),flush=True)
def clf():
    return SGDClassifier(loss="log_loss",class_weight="balanced",alpha=2e-5,max_iter=80,tol=1e-4,random_state=762)
def eval_binary(y,p,t):
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/max(1,tp+fn),false_positive=fp/max(1,fp+tn))
def run(work):
    parity(work)
    rows=get(work)
    with (work/"massive.tar.gz").open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()=="4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
    a,b=rows["train"],rows["dev"];assert len(a)==22599 and len(b)==3925
    ax,bx=matrix([r[0] for r in a]),matrix([r[0] for r in b]);model=clf().fit(ax,[r[1] for r in a]);assert len(model.classes_)==60
    y=np.array([r[1] for r in b]);p=model.predict(bx)
    ie=dict(train=len(a),dev=len(b),accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,average="macro")),languages={l:float(np.mean(p[np.array([r[2]==l for r in b])]==y[np.array([r[2]==l for r in b])])) for l in ("en-US","tr-TR")})
    print("V7_MOBILE_INTENT",json.dumps(ie),flush=True)
    weights=[np.c_[model.intercept_,model.coef_].astype("<f4")];intents=list(model.classes_)
    del ax,bx,a,b,rows,model
    repo="morenolq/lapsus";rev="bd5067e0378baa131417cdfd5608bdd2be41d079";meta=HfApi(token=False).dataset_info(repo,revision=rev,files_metadata=True)
    assert meta.sha==rev and license_of(meta)=="cc-by-2.0" and not meta.private and not meta.gated
    fs={s.rfilename:s for s in meta.siblings};card=checked(repo,rev,fs["README.md"],work).read_text();assert "CC0" in card and "Apache-2.0" in card
    attribution=checked(repo,rev,fs["ATTRIBUTION.md"],work).read_text()
    data={k:[] for k in ("train","cal","dev")};seen_ids=set();seen_text=set();seen_clean=set()
    def norm(s):return unicodedata.normalize("NFKC",s).casefold().strip()
    for split in ("train","validation"):
        shards=sorted([s for s in meta.siblings if s.rfilename.startswith("en/") and pathlib.PurePosixPath(s.rfilename).name.startswith(split) and s.rfilename.endswith(".parquet") and isinstance(s.size,int) and 0<s.size<=32*1024**2],key=lambda s:s.rfilename);assert shards
        for s in shards:
            p=checked(repo,rev,s,work)
            for b in pq.ParquetFile(p).iter_batches(batch_size=512,columns=["lang","text","clean_text","binary","multilabel","source_id","license"]):
                for r in b.to_pylist():
                    if r["lang"]!="en" or r["license"]!="CC0-1.0":continue
                    t,c=norm(r["text"]),norm(r["clean_text"]);sid=str(r["source_id"])
                    if not t or not c or sid in seen_ids or t in seen_text or c in seen_clean:continue
                    labels=[int(r["binary"])]+[int(v) for v in r["multilabel"]];assert len(labels)==6 and set(labels)<={0,1}
                    seen_ids.add(sid);seen_text.add(t);seen_clean.add(c)
                    k="train" if split=="train" else ("cal" if int(hashlib.sha256(c.encode()).hexdigest()[:8],16)%2==0 else "dev")
                    # Train on original text because Android frontend handles case in the same way.
                    data[k].append((r["text"],labels))
    assert len(data["train"])>=8000 and min(len(data["cal"]),len(data["dev"]))>=300
    X={k:matrix([r[0] for r in v]) for k,v in data.items()};Y={k:np.asarray([r[1] for r in v]) for k,v in data.items()}
    classes=["detection","word_order","missing_word","repeated_word","agreement","wrong_function_word"];ge=[];gw=[]
    for i,name in enumerate(classes):
        assert all(set(y[:,i])=={0,1} for y in Y.values())
        m=clf().fit(X["train"],Y["train"][:,i]);assert list(m.classes_)==[0,1]
        cp=m.predict_proba(X["cal"])[:,1];dp=m.predict_proba(X["dev"])[:,1]
        opts=[(float(t),eval_binary(Y["cal"][:,i],cp,t)) for t in np.r_[np.arange(.5,1,.025),.995]]
        ok=[(t,r) for t,r in opts if (r["precision"] or 0)>=.95 and r["tp"]>=15 and r["recall"]>=.5]
        t,cr=max(ok,key=lambda z:z[1]["recall"]) if ok else (1.01,eval_binary(Y["cal"][:,i],cp,1.01));dr=eval_binary(Y["dev"][:,i],dp,t)
        result=dict(kind=name,threshold=t,cal=cr,dev=dr,dev_at_half=eval_binary(Y["dev"][:,i],dp,.5),synthetic_gate_pass=bool(ok and (dr["precision"] or 0)>=.95 and dr["recall"]>=.5))
        ge.append(result);gw.append(np.c_[m.intercept_,m.coef_].astype("<f4"));print("V7_MOBILE_GRAMMAR",json.dumps(result),flush=True)
    weights.append(np.concatenate(gw,axis=0))
    blob=np.concatenate(weights,axis=0).astype("<f4").tobytes();assert len(blob)==4*(60+6)*(DIM+1)
    out=pathlib.Path("android-lab/app/src/main/assets/language-mobile");out.mkdir(parents=True,exist_ok=True)
    (out/"weights.f32").write_bytes(blob)
    (out/"manifest.json").write_text(json.dumps(dict(dim=DIM,frontend="utf8-fnv1a-2to5-logcount-l2-v1",intent_classes=intents,grammar_classes=classes,intent_evaluation=ie,grammar_evaluation=ge,grammar_counts={k:len(v) for k,v in data.items()},massive_sha256="4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577",lapsus_revision=rev,weights_sha256=hashlib.sha256(blob).hexdigest(),release_approved=False),allow_nan=False,indent=2))
    (out/"NOTICE.txt").write_text("MASSIVE 1.1: Amazon.com Inc. or affiliates; SLURP text, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ ; https://github.com/alexa/massive . Lapsus: morenolq/lapsus, CC BY 2.0, CC0-1.0 source rows only; https://huggingface.co/datasets/"+repo+"/tree/"+rev+" ; https://creativecommons.org/licenses/by/2.0/ . New hashed-feature model trained on these sources; no source text packaged. Research only. See LAPSUS-ATTRIBUTION.txt.\n")
    (out/"LAPSUS-ATTRIBUTION.txt").write_text(attribution)
    print("V7_LANGUAGE_MOBILE_PACK",len(blob),flush=True)
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
