"""Temporal logit dynamics: independent CPU experiment, not release acceptance.
Official SpeechOcean762 archive and speaker partitions from pinned expert intake.
Frozen HuBERT, no hidden-state extraction, no audio/weights/individual rows exported.
"""
import argparse,collections,hashlib,json,math,unittest
from pathlib import Path
import numpy as np

def temporal(raw,weight,expected,phone_ids):
    raw=np.asarray(raw,dtype=float); w=np.asarray(weight,dtype=float); ids=np.asarray(phone_ids)
    if raw.ndim!=2 or w.shape!=(len(raw),) or ids.shape!=(39,) or not np.isfinite(raw).all() or not np.isfinite(w).all() or (w<0).any() or not 0<=expected<39:
        raise ValueError('invalid evidence')
    if w.sum()<.1:return None
    w=w/w.sum()
    log=raw[:,ids]; canonical=log[:,expected]; other=np.delete(log,expected,axis=1)
    margin=canonical-other.max(1)
    probs=np.exp(raw-raw.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
    entropy=-np.sum(probs*np.log(np.maximum(probs,1e-12)),axis=1)
    mean=lambda x:float(w@x)
    # Weighted soft-alignment trajectory; segments by cumulative posterior mass.
    phase=np.cumsum(w)-w/2
    out=[]
    for x in (canonical-raw.mean(1),margin,entropy):
        m=mean(x); sd=math.sqrt(max(0,mean((x-m)**2)))
        order=np.argsort(x);cw=np.cumsum(w[order])
        quant=[float(x[order[min(np.searchsorted(cw,q),len(x)-1)]]) for q in (.1,.5,.9)]
        thirds=[]
        for a,b in ((0,1/3),(1/3,2/3),(2/3,1.000001)):
            k=(phase>=a)&(phase<b); mass=w[k].sum()
            thirds.append(float(w[k]@x[k]/mass) if mass>0 else m)
        transition=np.minimum(w[1:],w[:-1]); change=float(transition@np.abs(np.diff(x))/transition.sum()) if transition.sum()>0 else 0.
        out.extend([m,sd,*quant,*thirds,change])
    base=np.r_[np.eye(39)[expected],w@probs[:,ids],mean(margin),mean(entropy)]
    return base,np.r_[base,out]

def main(work,cap):
    import torch
    from transformers import AutoFeatureExtractor,AutoModelForCTC
    from huggingface_hub import snapshot_download
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from expert_vote_training_v1 import data,posterior,MODEL,REV,PHONE,norm,choose,measure
    torch.set_num_threads(2)
    records=data(work)
    # Fixed per-speaker sample, same speaker-disjoint split as parallel training.
    groups=collections.defaultdict(list)
    for record,x in records:groups[record[1]].append((record,x))
    rng=np.random.default_rng(762); selected=[]
    for sp in sorted(groups):
        g=groups[sp];selected.extend(g[i] for i in rng.permutation(len(g))[:cap])
    del records,groups
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=['config.json','model.safetensors','vocab.json','preprocessor_config.json','tokenizer_config.json','special_tokens_map.json'])
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    vocab=json.load(open(folder+'/vocab.json')); mapping={norm(k):v for k,v in vocab.items() if norm(k) in PHONE}
    assert set(mapping)==set(PHONE)
    ids=np.array([mapping[p] for p in PHONE]); blank=model.config.pad_token_id
    rows={k:[] for k in ('fit','cal','dev')}
    for i,((part,sp,ref,y,avg),x) in enumerate(selected):
        with torch.inference_mode():
            raw=model(ex(x,sampling_rate=16000,return_tensors='pt').input_values).logits[0].float()
            lp=raw.log_softmax(-1).numpy(); raw=raw.numpy()
        w=posterior(lp,ids[ref],blank)
        for j in np.flatnonzero(np.isfinite(y).all(1)):
            feat=temporal(raw,w[j],int(ref[j]),ids) if w is not None else None
            rows[part].append((sp,int(ref[j]),y[j],feat))
        if (i+1)%100==0:print('TEMPORAL_PROGRESS',json.dumps(dict(records=i+1,total=len(selected))),flush=True)
    print('TEMPORAL_DATA',json.dumps(dict(records=len(selected),speakers={k:len({r[0] for r in v}) for k,v in rows.items()},slots={k:len(v) for k,v in rows.items()},covered={k:sum(r[3] is not None for r in v) for k,v in rows.items()})),flush=True)
    assert not(set(r[0] for r in rows['fit'])&set(r[0] for r in rows['cal'])) and not(set(r[0] for r in rows['fit'])&set(r[0] for r in rows['dev'])) and not(set(r[0] for r in rows['cal'])&set(r[0] for r in rows['dev']))
    for arm,index in [('pooled_baseline',0),('temporal_dynamics',1)]:
        def arrays(k):
            rs=rows[k];ix=np.array([i for i,r in enumerate(rs) if r[3] is not None]);return ix,np.stack([rs[i][3][index] for i in ix]),np.stack([r[2] for r in rs])
        fi,fx,fy=arrays('fit')
        # Soft rater probability through weighted binary duplicated examples.
        model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=5,random_state=762)
        target=fy[fi,0]; n=len(fi)
        model.fit(np.concatenate([fx,fx]),np.r_[np.ones(n),np.zeros(n)],sample_weight=np.r_[target,1-target])
        pred={}; labels={}
        for k in ('cal','dev'):
            ix,x,y=arrays(k);q=np.full(len(y),-np.inf);q[ix]=model.predict_proba(x)[:,1];pred[k]=q;labels[k]=y
        strict,front=choose(labels['cal'],pred['cal'])
        report=dict(arm=arm,strict_threshold=strict,frontier_threshold=front,dev_strict=measure(labels['dev'],pred['dev'],strict) if strict is not None else None,dev_frontier=measure(labels['dev'],pred['dev'],front) if front is not None else None,cal_strict=measure(labels['cal'],pred['cal'],strict) if strict is not None else None,cal_frontier=measure(labels['cal'],pred['cal'],front) if front is not None else None,release_eligible=False)
        print('TEMPORAL_RESULT',json.dumps(report,allow_nan=False),flush=True)
    print('TEMPORAL_TERMINAL',json.dumps(dict(scope='fixed subset, reused Mandarin L1 official corpus, majority error detection not edit identity; no independent acceptance',release_eligible=False)),flush=True)

class Tests(unittest.TestCase):
    def test_shapes(self):
        a,b=temporal(np.ones((9,43)),np.ones(9),0,np.arange(39))
        self.assertEqual(a.shape,(80,));self.assertEqual(b.shape,(107,))
        self.assertTrue(np.isfinite(b).all())
    def test_order_sensitive(self):
        r=np.zeros((9,43));r[:,0]=np.arange(9)
        a,b=temporal(r,np.ones(9),0,np.arange(39))
        c,d=temporal(r[::-1],np.ones(9),0,np.arange(39))
        self.assertTrue(np.allclose(a,c));self.assertFalse(np.allclose(b,d))
    def test_missing(self):self.assertIsNone(temporal(np.zeros((3,43)),np.zeros(3),0,np.arange(39)))
    def test_invalid(self):
        with self.assertRaises(ValueError):temporal(np.zeros((3,43)),np.array([1,-1,1]),0,np.arange(39))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path);p.add_argument('--per-speaker',type=int,default=4);a=p.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.work:
        a.work.mkdir(parents=True,exist_ok=True);main(a.work,a.per_speaker)
