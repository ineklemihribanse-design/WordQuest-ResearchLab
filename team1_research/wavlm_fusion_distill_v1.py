"""Matched WavLM/HuBERT fusion and compact head distillation pilot.
Frozen backbones; shared HuBERT alignment; public research data only.
No model, row, audio or embedding export. No product approval.
"""
import argparse, collections, hashlib, json, time, unittest
from pathlib import Path
import numpy as np
WAVLM="microsoft/wavlm-base-plus"
REV_W="98fd61b9c652129c839c0a25a05987d8f59256a4"
SHA_W="1a252e49ddf1897f1f07f0d73c2a7cca86a05b0ad8d0189a6edc0ad3e55f1ae6"

def speaker_groups(speakers):
    s=sorted(set(speakers),key=lambda x:hashlib.sha256(("wavlm-teacher:"+str(x)).encode()).digest())
    if len(s)<4:raise ValueError("insufficient speakers")
    return set(s[:len(s)//2]),set(s[len(s)//2:])

def blend(human,teacher,alpha=.5):
    a=np.asarray(human,dtype=float);b=np.asarray(teacher,dtype=float)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or min(a.min(),b.min())<0 or max(a.max(),b.max())>1 or not 0<=alpha<=1:
        raise ValueError("invalid probability")
    return (1-alpha)*a+alpha*b

def collect(work,cap):
    import torch
    from transformers import AutoFeatureExtractor, AutoModel, AutoModelForCTC
    from huggingface_hub import snapshot_download,model_info
    from expert_vote_training_v1 import data,posterior,MODEL,REV,PHONE,norm
    torch.set_num_threads(2)
    meta=model_info(WAVLM,revision=REV_W,token=False)
    assert meta.sha==REV_W and not meta.private and not meta.gated
    allowed=["config.json","model.safetensors","preprocessor_config.json"]
    wf=snapshot_download(WAVLM,revision=REV_W,allow_patterns=allowed,token=False)
    with (Path(wf)/"model.safetensors").open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==SHA_W
    hf=snapshot_download(MODEL,revision=REV,allow_patterns=allowed+["vocab.json","tokenizer_config.json","special_tokens_map.json"],token=False)
    we=AutoFeatureExtractor.from_pretrained(wf,local_files_only=True,trust_remote_code=False)
    he=AutoFeatureExtractor.from_pretrained(hf,local_files_only=True,trust_remote_code=False)
    wm=AutoModel.from_pretrained(wf,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    hm=AutoModelForCTC.from_pretrained(hf,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    assert list(wm.config.conv_kernel)==list(hm.config.conv_kernel) and list(wm.config.conv_stride)==list(hm.config.conv_stride)
    vocab=json.loads((Path(hf)/"vocab.json").read_text());ids={norm(k):v for k,v in vocab.items() if norm(k) in PHONE};assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]); blank=hm.config.pad_token_id
    records=data(work);by=collections.defaultdict(list)
    for r,x in records:by[r[1]].append((r,x))
    rng=np.random.default_rng(762);selected=[]
    for sp in sorted(by):
        g=by[sp];selected.extend(g[i] for i in rng.permutation(len(g))[:cap])
    del records,by
    proj=(rng.normal(size=(wm.config.hidden_size,96))/np.sqrt(wm.config.hidden_size)).astype("f")
    rows=collections.defaultdict(list)
    for i,((part,sp,ref,y,avg),x) in enumerate(selected):
        with torch.inference_mode():
            lp=hm(he(x,sampling_rate=16000,return_tensors="pt").input_values).logits[0].float().log_softmax(-1).numpy()
            z=wm(we(x,sampling_rate=16000,return_tensors="pt").input_values,output_hidden_states=True).hidden_states[6][0].float().numpy()@proj
        w=posterior(lp,tid[ref],blank) if len(lp)==len(z) else None
        for j in np.flatnonzero(np.isfinite(y).all(1)):
            v=None
            if w is not None and w[j].sum()>=.1:
                a=w[j]/w[j].sum();p=a@np.exp(lp[:,tid]);e=int(ref[j]);h=np.r_[np.eye(39)[e],p,np.log(max(p[e],1e-12)),np.log(max(w[j].sum(),.001))]
                mu=a@z;sd=np.sqrt(np.maximum(a@(z-mu)**2,0));v=(h,np.r_[h[:39],mu,sd])
                if not all(np.isfinite(q).all() for q in v):v=None
            rows[part].append((sp,int(ref[j]),y[j],v))
        if (i+1)%50==0:print("WAVLM_PROGRESS",json.dumps(dict(records=i+1,total=len(selected))),flush=True)
    print("WAVLM_DATA",json.dumps(dict(records=len(selected),slots={k:len(v) for k,v in rows.items()},covered={k:sum(r[3] is not None for r in v) for k,v in rows.items()},revision=REV_W)),flush=True)
    return rows

def train(rows):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from expert_vote_training_v2 import choose
    from expert_vote_acceptance_audit_v1 import evaluate
    speakers={k:{r[0] for r in rows[k]} for k in ("fit","cal","dev")}
    assert not(speakers["fit"]&speakers["cal"] or speakers["fit"]&speakers["dev"] or speakers["cal"]&speakers["dev"])
    teacher_sp,student_sp=speaker_groups(speakers["fit"])
    def arrays(k):
        rs=rows[k];ix=np.array([i for i,r in enumerate(rs) if r[3] is not None],dtype=int)
        return ix,np.stack([rs[i][3][0] for i in ix]),np.stack([rs[i][3][1] for i in ix]),np.stack([r[2] for r in rs])
    parts={k:arrays(k) for k in ("fit","cal","dev")}
    fi,h,w,y=parts["fit"];a=np.array([rows["fit"][i][0] in teacher_sp for i in fi]);b=~a;target=np.rint(y[fi,0]*5)/5
    assert a.sum()>=100 and b.sum()>=100 and (target[a]>=.6).sum()>=10 and (target[b]>=.6).sum()>=10
    def softfit(model,x,q):
        n=len(q);model.fit(np.r_[x,x],np.r_[np.ones(n),np.zeros(n)],sample_weight=np.r_[q,1-q]);return model
    def xfor(name,h,w):
        return h if name.startswith("hubert") or name.startswith("student") else w if name=="wavlm" else np.c_[h,w[:,39:]]
    arms={}
    for name in ("hubert","wavlm","fusion"):
        x=xfor(name,h,w);arms[name]=softfit(HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=762),x[a],target[a])
    pseudo=arms["fusion"].predict_proba(xfor("fusion",h,w)[b])[:,1]
    for name,q in (("student_human",target[b]),("student_distilled",blend(target[b],pseudo))):
        sc=StandardScaler().fit(h[b]);m=softfit(LogisticRegression(C=.3,max_iter=300,random_state=762),sc.transform(h[b]),q);arms[name]=make_pipeline(sc,m)
    for name,m in arms.items():
        pred={};labels={};timing={}
        for k in ("cal","dev"):
            ix,h,w,y=parts[k];x=xfor(name,h,w);q=np.full(len(y),-np.inf);start=time.perf_counter();q[ix]=m.predict_proba(x)[:,1];timing[k]=1000*(time.perf_counter()-start)/len(ix);pred[k]=q;labels[k]=y
        strict,front=choose(labels["cal"],pred["cal"])
        for policy,t in (("strict",strict),("frontier",front)):
            for k in ("cal","dev"):
                rs=rows[k];r=evaluate(labels[k],pred[k],np.array([v[0] for v in rs]),np.array([v[1] for v in rs],dtype=int),t,bootstrap=200)
                print("WAVLM_RESULT",json.dumps(dict(arm=name,policy=policy,split=k,threshold=t,metrics=r["total"],intervals=r["cluster_intervals"],head_ms_per_slot=timing[k],release_eligible=False),allow_nan=False),flush=True)
    print("WAVLM_TERMINAL",json.dumps(dict(teacher_speakers=len(teacher_sp),student_speakers=len(student_sp),arms=list(arms),scope="frozen encoders; shared alignment; small head distillation only, reused official data, no independent acceptance or exact edit identity",release_eligible=False)),flush=True)

class Tests(unittest.TestCase):
    def test_split(self):
        a,b=speaker_groups(range(10));self.assertEqual(len(a),5);self.assertFalse(a&b)
    def test_small(self):
        with self.assertRaises(ValueError):speaker_groups(range(3))
    def test_blend(self):self.assertTrue(np.allclose(blend([0,1],[.4,.6]),[.2,.8]))
    def test_invalid(self):
        with self.assertRaises(ValueError):blend([0],[float("nan")])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path);p.add_argument("--per-speaker",type=int,default=2);a=p.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.work:a.work.mkdir(parents=True,exist_ok=True);train(collect(a.work,a.per_speaker))
