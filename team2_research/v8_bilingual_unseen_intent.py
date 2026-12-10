"""Bilingual held-out intent detection on verified MASSIVE 1.1.
Unseen intent simulation, not genuine learner-domain OOS. Official test untouched.
Calibration OOS labels and development OOS labels are disjoint.
"""
import argparse,hashlib,json,tempfile
import numpy as np
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from v8_intent_depth import get
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def threshold_grid(scores,method,languages,language):
    s=np.asarray(scores[method]);l=np.asarray(languages)
    assert s.ndim==l.ndim==1 and s.shape==l.shape and np.isfinite(s).all()
    v=s[l==language]
    assert len(v)>0
    return np.unique(np.r_[0.,np.quantile(v,np.linspace(0,1,201)),1.000001])
def selftest():
    s={'max_probability':np.array([.1,.2,.3,.4]),'margin':np.array([.5,.6,.7,.8])}
    l=np.array(['en-US','tr-TR','en-US','tr-TR'])
    for method in s:
        for language in ('en-US','tr-TR'):
            a=threshold_grid(s,method,l,language)
            v=s[method][l==language]
            assert a[0]==0. and a[-1]==1.000001 and np.isclose(a[1],v.min()) and np.isclose(a[-2],v.max())
    emit(event='V8_OOS_THRESHOLD_REGRESSION_OK')
def run(rows):
    labels=sorted({r[1] for r in rows['train']},key=lambda s:hashlib.sha256(('v8-oos-762:'+s).encode()).hexdigest())
    assert len(labels)==60
    fit_labels=set(labels[:40]);cal_oos=set(labels[40:50]);dev_oos=set(labels[50:])
    assert not cal_oos&dev_oos
    def is_cal(r):return int(hashlib.sha256(r[4].encode()).hexdigest()[:8],16)%5==0
    fit=[r for r in rows['train'] if r[1] in fit_labels and not is_cal(r)]
    cal=[r for r in rows['train'] if (r[1] in fit_labels and is_cal(r)) or r[1] in cal_oos]
    dev=[r for r in rows['dev'] if r[1] in fit_labels|dev_oos]
    assert not {r[4] for r in fit}&{r[4] for r in cal+dev}
    assert not {r[3] for r in fit}&{r[3] for r in cal+dev}
    assert not {r[4] for r in cal}&{r[4] for r in dev}
    emit(event='v8_bilingual_oos_cohort',fit=len(fit),cal=len(cal),dev=len(dev),fit_classes=len(fit_labels),cal_oos_classes=sorted(cal_oos),dev_oos_classes=sorted(dev_oos),test_used=False)
    vector=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=120000,sublinear_tf=True))])
    x=vector.fit_transform([r[0] for r in fit])
    clf=LogisticRegression(C=8,max_iter=250,random_state=762,class_weight='balanced')
    clf.fit(x,[r[1] for r in fit])
    def outputs(rs):
        p=clf.predict_proba(vector.transform([r[0] for r in rs]));rank=np.sort(p,axis=1)
        return {'max_probability':rank[:,-1],'margin':rank[:,-1]-rank[:,-2],'negative_entropy':1+np.sum(p*np.log(np.maximum(p,1e-12)),axis=1)/np.log(p.shape[1])},clf.classes_[p.argmax(1)]
    cs,cp=outputs(cal);ds,dp=outputs(dev)
    def prepare(rs):
        return np.array([r[1] for r in rs]),np.array([r[2] for r in rs])
    cy,cl=prepare(cal);dy,dl=prepare(dev)
    def measure(y,p,s,l,t,language):
        use=l==language;inside=np.isin(y,list(fit_labels))&use;outside=~np.isin(y,list(fit_labels))&use
        assert inside.sum()>=100 and outside.sum()>=50
        accept=inside&(s>=t);reject=outside&(s<t)
        return dict(id_count=int(inside.sum()),oos_count=int(outside.sum()),id_coverage=float(accept.sum()/inside.sum()),id_accepted_accuracy=float((accept&(y==p)).sum()/max(1,accept.sum())),oos_recall=float(reject.sum()/outside.sum()),auroc=float(roc_auc_score(inside[use],s[use])))
    for lang in ('en-US','tr-TR'):
        for method in cs:
            thresholds=threshold_grid(cs,method,cl,lang)
            candidates=[(float(t),measure(cy,cp,cs[method],cl,t,lang)) for t in thresholds]
            def gate(q):return q['id_coverage']>=.65 and q['id_accepted_accuracy']>=.90 and q['oos_recall']>=.80
            ok=[(t,q) for t,q in candidates if gate(q)]
            t,q=max(ok,key=lambda v:v[1]['id_coverage']) if ok else (1.000001,measure(cy,cp,cs[method],cl,1.000001,lang))
            d=measure(dy,dp,ds[method],dl,t,lang)
            emit(experiment='v8_bilingual_unseen_intent',language=lang,method=method,threshold=t,cal=q,dev=d,quality_gate_pass=bool(ok and gate(d)),scope='simulated unseen MASSIVE categories; no genuine learner OOS or deployment validation',release_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');args=p.parse_args()
    selftest()
    if not args.selftest:
        with tempfile.TemporaryDirectory() as w:run(get(w))
