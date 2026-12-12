"""Research pilot: independent wav2vec2 discrete acoustic reference.
Not a reproduction of native-token LM/DTW. HuBERT provides shared alignment
only; accepted learner fit speakers provide the codebook and reference.
No audio, embeddings, model weights, or individual rows leave the runner.
"""
import argparse, collections, hashlib, json, unittest
from pathlib import Path
import numpy as np

ALT="facebook/wav2vec2-base-960h"
ALT_REV="22aad52d435eb6dbaf354bdad9b0da84ce7d6156"

def sample_frames(hidden, weights, count=8):
    h=np.asarray(hidden,dtype=np.float32);w=np.asarray(weights,dtype=float)
    if h.ndim!=2 or w.shape!=(len(h),) or not np.isfinite(h).all() or not np.isfinite(w).all() or (w<0).any():
        raise ValueError("invalid alignment")
    if w.sum()<.1:return None
    c=np.cumsum(w/w.sum());j=np.searchsorted(c,(np.arange(count)+.5)/count)
    return h[np.minimum(j,len(h)-1)]

def token_stats(codes, expected, conditional, global_prob):
    codes=np.asarray(codes,dtype=int)
    if codes.ndim!=1 or not len(codes) or min(codes)<0 or max(codes)>=len(global_prob):raise ValueError("code IDs")
    p=conditional[expected]
    surprise=-np.log(p[codes]);glob=-np.log(global_prob[codes]);delta=surprise-glob
    return np.array([surprise.mean(),surprise.std(),surprise.max(),delta.mean(),delta.max(),len(set(codes))/len(codes),np.mean(codes[1:]!=codes[:-1]) if len(codes)>1 else 0.],dtype=np.float32)

def reference_prob(codes, phones, k, alpha=1.):
    counts=np.full((39,k),alpha,dtype=float)
    for c,p in zip(codes,phones):np.add.at(counts[int(p)],c,1.)
    g=counts.sum(0);g/=g.sum()
    # shrink sparse phone distributions to global probability
    prior=counts+20*g[None,:]
    return prior/prior.sum(1,keepdims=True),g

def collect(work,cap):
    import torch
    from transformers import AutoFeatureExtractor,AutoModel,AutoModelForCTC
    from huggingface_hub import snapshot_download,model_info
    from expert_vote_training_v1 import data,posterior,MODEL,REV,PHONE,norm
    torch.set_num_threads(2)
    records=data(work);groups=collections.defaultdict(list)
    for r,x in records:groups[r[1]].append((r,x))
    rng=np.random.default_rng(762);selected=[]
    for sp in sorted(groups):
        g=groups[sp];selected.extend(g[i] for i in rng.permutation(len(g))[:cap])
    del records,groups
    meta=model_info(ALT,revision=ALT_REV,token=False)
    assert meta.sha==ALT_REV and not meta.private and not meta.gated
    card=meta.card_data.to_dict() if meta.card_data else {}
    assert card.get("license")=="apache-2.0","alternative model license metadata changed"
    allowed=["config.json","model.safetensors","preprocessor_config.json","feature_extractor_config.json"]
    alt=snapshot_download(ALT,revision=ALT_REV,allow_patterns=allowed,token=False)
    teacher=snapshot_download(MODEL,revision=REV,allow_patterns=allowed+["vocab.json","tokenizer_config.json","special_tokens_map.json"],token=False)
    ae=AutoFeatureExtractor.from_pretrained(alt,local_files_only=True,trust_remote_code=False)
    he=AutoFeatureExtractor.from_pretrained(teacher,local_files_only=True,trust_remote_code=False)
    am=AutoModel.from_pretrained(alt,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    hm=AutoModelForCTC.from_pretrained(teacher,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    assert list(am.config.conv_kernel)==list(hm.config.conv_kernel) and list(am.config.conv_stride)==list(hm.config.conv_stride)
    vocab=json.loads((Path(teacher)/"vocab.json").read_text())
    ids={norm(k):v for k,v in vocab.items() if norm(k) in PHONE}
    assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]); blank=hm.config.pad_token_id
    # Fixed random projection, never fit on held speakers.
    proj=(rng.normal(size=(am.config.hidden_size,48))/np.sqrt(am.config.hidden_size)).astype("f")
    rows=collections.defaultdict(list)
    for i,((part,sp,ref,y,avg),x) in enumerate(selected):
        with torch.inference_mode():
            lp=hm(he(x,sampling_rate=16000,return_tensors="pt").input_values).logits[0].float().log_softmax(-1).numpy()
            z=am(ae(x,sampling_rate=16000,return_tensors="pt").input_values,output_hidden_states=True).hidden_states[6][0].float().numpy()@proj
        w=posterior(lp,tid[ref],blank) if len(lp)==len(z) else None
        for j in np.flatnonzero(np.isfinite(y).all(1)):
            feat=None
            if w is not None:
                frames=sample_frames(z,w[j])
                if frames is not None:
                    ww=w[j]/w[j].sum();p=ww@np.exp(lp[:,tid]);e=int(ref[j])
                    base=np.r_[np.eye(39)[e],p,np.log(max(p[e],1e-12)),float(w[j].sum())]
                    feat=(base,frames)
            rows[part].append((sp,int(ref[j]),y[j],feat))
        if (i+1)%50==0:print("DISCRETE_PROGRESS",json.dumps(dict(records=i+1,total=len(selected))),flush=True)
    print("DISCRETE_DATA",json.dumps(dict(records=len(selected),slots={k:len(v) for k,v in rows.items()},covered={k:sum(r[3] is not None for r in v) for k,v in rows.items()},revision=ALT_REV)),flush=True)
    return rows

def train(rows):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier
    from expert_vote_training_v2 import choose
    from expert_vote_acceptance_audit_v1 import evaluate
    fit_speakers=sorted({r[0] for r in rows["fit"]},key=lambda s:hashlib.sha256(("discrete-bank-v1:"+s).encode()).digest())
    assert len(fit_speakers)>=20
    bank_speakers=set(fit_speakers[:len(fit_speakers)//3])
    assert not(set(fit_speakers)&{r[0] for r in rows["cal"]} or set(fit_speakers)&{r[0] for r in rows["dev"]} or {r[0] for r in rows["cal"]}&{r[0] for r in rows["dev"]})
    bank=[r for r in rows["fit"] if r[0] in bank_speakers and r[3] is not None and round(float(r[2][0])*5)==0]
    assert len(bank)>=128
    x=np.concatenate([r[3][1] for r in bank]);sc=StandardScaler().fit(x)
    km=MiniBatchKMeans(n_clusters=64,batch_size=1024,n_init=3,random_state=762).fit(sc.transform(x))
    codes=[km.predict(sc.transform(r[3][1])) for r in bank]
    cond,glob=reference_prob(codes,[r[1] for r in bank],64)
    print("DISCRETE_BANK",json.dumps(dict(bank_speakers=len(bank_speakers),detector_speakers=len(fit_speakers)-len(bank_speakers),accepted_slots=len(bank),codebook=64)),flush=True)
    def arrays(part):
        rs=rows[part];ix=np.array([i for i,r in enumerate(rs) if r[3] is not None and (part!="fit" or r[0] not in bank_speakers)],dtype=int)
        q=np.stack([rs[i][3][0] for i in ix])
        frame=np.concatenate([rs[i][3][1] for i in ix]);c=km.predict(sc.transform(frame)).reshape(len(ix),8)
        z=np.stack([token_stats(a,rs[i][1],cond,glob) for a,i in zip(c,ix)])
        return ix,q,z,np.stack([r[2] for r in rs])
    parts={k:arrays(k) for k in ("fit","cal","dev")}
    fi,fit_base,fit_discrete,fit_votes=parts["fit"]
    for arm in ("hubert_pooled","discrete_only","joint"):
        def features(b,z):
            return b if arm=="hubert_pooled" else np.c_[b[:,:39],z] if arm=="discrete_only" else np.c_[b,z]
        m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=762)
        target=np.rint(fit_votes[fi,0]*5)/5;X=features(fit_base,fit_discrete);n=len(fi)
        assert len(X)==len(target)==n
        m.fit(np.r_[X,X],np.r_[np.ones(n),np.zeros(n)],sample_weight=np.r_[target,1-target])
        scores={};labels={}
        for k in ("cal","dev"):
            ix,eval_base,eval_discrete,eval_votes=parts[k];q=np.full(len(eval_votes),-np.inf);q[ix]=m.predict_proba(features(eval_base,eval_discrete))[:,1];scores[k]=q;labels[k]=eval_votes
        strict,front=choose(labels["cal"],scores["cal"])
        for name,t in (("strict",strict),("frontier",front)):
            for k in ("cal","dev"):
                rs=rows[k];r=evaluate(labels[k],scores[k],np.array([v[0] for v in rs]),np.array([v[1] for v in rs],dtype=int),t,bootstrap=200)
                print("DISCRETE_RESULT",json.dumps(dict(arm=arm,policy=name,split=k,threshold=t,metrics=r["total"],intervals=r["cluster_intervals"],release_eligible=False),allow_nan=False),flush=True)
    print("DISCRETE_TERMINAL",json.dumps(dict(scope="fixed small reused SLR101 sample; shared alignment; majority error detection not exact identity; not native-only token LM reproduction",release_eligible=False)),flush=True)

class Tests(unittest.TestCase):
    def test_frames(self):
        x=np.arange(12).reshape(4,3);r=sample_frames(x,[0,1,0,0]);self.assertTrue(np.all(r==x[1]))
    def test_missing(self):self.assertIsNone(sample_frames(np.zeros((4,3)),[0,0,0,0]))
    def test_probs(self):
        p,g=reference_prob([[0,0,1],[2,2,2]],[1,2],3)
        self.assertTrue(np.allclose(p.sum(1),1));self.assertGreater(p[1,0],p[1,2])
        self.assertEqual(token_stats([0,1],1,p,g).shape,(7,))
    def test_all_arms_unequal_partitions(self):
        import contextlib,io
        rng=np.random.default_rng(762);rows={}
        for part,speakers,n in (("fit",24,24),("cal",4,23),("dev",5,21)):
            rs=[]
            for sp in range(speakers):
                for i in range(n):
                    y=np.array([.6,.2,.2] if i%6==0 else [0,0,1],dtype="f")
                    e=i%39
                    base=np.r_[np.eye(39)[e],rng.normal(size=41)]
                    frame=rng.normal(size=(8,48)).astype("f")
                    rs.append((part+str(sp),e,y,(base,frame)))
            rows[part]=rs
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):train(rows)
        reports=[json.loads(line.split(" ",1)[1]) for line in buf.getvalue().splitlines() if line.startswith("DISCRETE_RESULT ")]
        self.assertEqual(len(reports),12)
        self.assertEqual({r["arm"] for r in reports},{"hubert_pooled","discrete_only","joint"})
        for r in reports:self.assertEqual(r["metrics"]["slots"],len(rows[r["split"]]))
    def test_invalid(self):
        with self.assertRaises(ValueError):sample_frames(np.zeros((3,2)),[0,-1,1])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path);p.add_argument("--per-speaker",type=int,default=2);a=p.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.work:a.work.mkdir(parents=True,exist_ok=True);train(collect(a.work,a.per_speaker))
