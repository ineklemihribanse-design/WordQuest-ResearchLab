"""Train a portable Team1 stress arm using the exact prior CC-BY-4.0 cohort.
No reused score claims: same JVM feature extractor is used during training and on Android.
"""
import hashlib,io,json,math,pathlib,struct,subprocess,tempfile
import numpy as np,pyarrow.parquet as pq,soundfile as sf
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from huggingface_hub import HfApi,hf_hub_download
repo="HaitongSUN/prosodic-abx";rev="d607806619aba678030dac10ea086fb19347205a";expected="062bba8dac1c4c97f1206f04cb6abdb499a3bed97817dcb5dda172009923fa37"
info=HfApi(token=False).dataset_info(repo,revision=rev,files_metadata=True)
assert info.sha==rev and info.card_data.to_dict().get("license")=="cc-by-4.0" and not info.private and not info.gated
p=pathlib.Path(hf_hub_download(repo,"english_stress/english_stress.parquet",repo_type="dataset",revision=rev,token=False))
with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==expected
pf=pq.ParquetFile(p);assert pf.metadata.num_rows==598
rows=[];seen={}
with tempfile.TemporaryDirectory() as work:
    work=pathlib.Path(work);src="android-lab/app/src/main/java/com/wordquest/speechlab/research/StressFeatures.java"
    subprocess.run(["javac","-d",str(work),src],check=True)
    with (work/"pcm.bin").open("wb") as f:
        for batch in pf.iter_batches(batch_size=12,columns=["audio","speaker","target","target_onset","target_offset","label"]):
            for r in batch.to_pylist():
                if r["label"] not in (1,2):continue
                raw=r["audio"]["bytes"];digest=hashlib.sha256(raw).digest()
                if digest in seen:
                    assert seen[digest]==r["speaker"];continue
                seen[digest]=r["speaker"]
                x,sr=sf.read(io.BytesIO(raw),dtype="float32")
                if x.ndim!=1 or not np.isfinite(x).all() or sr<=0:continue
                if sr!=16000:
                    g=math.gcd(16000,sr);x=resample_poly(x,16000//g,sr//g)
                a,b=round(r["target_onset"]*16000),round(r["target_offset"]*16000)
                if not(0<=a<b<=len(x)+16 and 2880<=b-a<=32000):continue
                q=np.rint(np.clip(x[a:min(b,len(x))],-1,32767/32768)*32768).astype(">i2")
                if not 2880<=len(q)<=32000:continue
                f.write(struct.pack(">i",len(q)));f.write(q.tobytes())
                rows.append((r["speaker"],r["target"],int(r["label"])))
    subprocess.run(["java","-cp",str(work),"com.wordquest.speechlab.research.StressFeatures",str(work/"pcm.bin"),str(work/"features.csv")],check=True,timeout=300)
    lines=(work/"features.csv").read_text().splitlines();assert len(lines)==len(rows)
    keep=[i for i,v in enumerate(lines) if v!="SKIP"];X=np.array([[float(x) for x in lines[i].split(",")] for i in keep]);rows=[rows[i] for i in keep]
S,W,Y=map(np.asarray,zip(*rows));Y=Y.astype(int)
assert X.shape==(len(Y),34) and np.isfinite(X).all() and len(Y)>=500 and len(set(S))>=8 and len(set(W))>=12 and set(Y)=={1,2}
def split(v):
    u=sorted(set(v),key=lambda x:hashlib.sha256(("stress-v1:"+str(x)).encode()).digest())
    return np.array([u.index(x)%3 for x in v])
sg,wg=split(S),split(W)
def fit(f):
    return make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=400,random_state=762)).fit(X[f],Y[f])
metrics={}
for scheme in ("speaker_holdout","speaker_and_word_holdout"):
    pred=np.zeros(len(Y),int);coverage=np.zeros(len(Y),int);base=np.zeros(len(Y),int)
    for i in range(3):
        for j in (range(3) if scheme=="speaker_and_word_holdout" else [None]):
            f=sg!=i;v=sg==i
            if j is not None:f=f&(wg!=j);v=v&(wg==j)
            if not v.any():continue
            assert not(set(S[f])&set(S[v])) and len(set(Y[f]))==2
            if j is not None:assert not(set(W[f])&set(W[v]))
            coverage[v]+=1;pred[v]=fit(f).predict(X[v]);base[v]=np.argmax(np.bincount(Y[f]))
    assert np.all(coverage==1)
    metrics[scheme]=dict(accuracy=float(accuracy_score(Y,pred)),balanced_accuracy=float(balanced_accuracy_score(Y,pred)),macro_f1=float(f1_score(Y,pred,average="macro")),majority_balanced_accuracy=float(balanced_accuracy_score(Y,base)))
    print("MOBILE_STRESS_HELD",scheme,json.dumps(metrics[scheme]),flush=True)
# Final fit is a separate research artifact; held results are cross-validation, not independent acceptance.
model=fit(np.ones(len(Y),bool));sc,lr=model.steps[0][1],model.steps[1][1]
assert list(lr.classes_)==[1,2]
weights=lr.coef_[0]/sc.scale_;bias=float(lr.intercept_[0]-np.dot(weights,sc.mean_))
z=X@weights+bias;prob=1/(1+np.exp(-np.clip(z,-700,700)))
assert np.max(np.abs(prob-model.predict_proba(X)[:,1]))<1e-10
out=pathlib.Path("android-lab/app/src/main/assets/stress-mobile");out.mkdir(parents=True,exist_ok=True)
m=dict(kind="two_syllable_mobile_logistic_v1",sample_rate=16000,feature_dim=34,weights=weights.tolist(),bias=bias,dataset=repo,dataset_revision=rev,dataset_sha256=expected,license="CC BY 4.0",records=len(Y),speakers=len(set(S)),words=len(set(W)),evaluation=metrics,scope="new portable feature arm; human stress labels, isolated word boundaries; not independent learner validation",release_approved=False)
(out/"model.json").write_text(json.dumps(m,allow_nan=False,indent=2))
(out/"NOTICE.txt").write_text("Training data: Haitong SUN et al., Prosodic ABX, CC BY 4.0. https://huggingface.co/datasets/"+repo+"/tree/"+rev+" . License: https://creativecommons.org/licenses/by/4.0/ . New mobile feature frontend and logistic head, research only. No source audio or individual labels are distributed.\n")
print("MOBILE_STRESS_PACK",len(Y),json.dumps(metrics),flush=True)
