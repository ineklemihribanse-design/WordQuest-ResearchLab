"""CLINC150 independent English OOS research, not Lena-domain acceptance.
Larson et al. (EMNLP 2019), upstream CC BY 3.0. Official test untouched.
Training-only model fit; normalized-text disjoint calibration/development.
"""
import hashlib,json,unicodedata,urllib.request
import numpy as np
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,accuracy_score
REV='828f8093932c8fe6ca7936c3d2e52903b1c523de'
BASE='https://raw.githubusercontent.com/clinc/oos-eval/'+REV+'/'
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def get(path,sha,cap):
    with urllib.request.urlopen(BASE+path,timeout=90) as r:raw=r.read(cap+1)
    assert 0<len(raw)<=cap
    assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==sha
    return raw
def normalize(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def run():
    license=get('LICENSE','1a16e05564d2aaa880bbe9e506a0a0226d8742cc',65536)
    assert b'Attribution 3.0 Unported' in license
    raw=get('data/data_full.json','7a7b26c5f2dfbbf213f3e67d2dd0727e1af545aa',5*1024**2)
    data=json.loads(raw)
    seen=set()
    def rows(k):
        out=[]
        for text,label in data[k]:
            text=normalize(text)
            if not text or text in seen:continue
            seen.add(text);out.append((text,label))
        return out
    train=rows('train')
    # Separate calibration from original in-scope training by stable hash.
    def cal_hash(t):return int(hashlib.sha256(t.encode()).hexdigest()[:8],16)%5==0
    fit=[r for r in train if not cal_hash(r[0])];cal=[r for r in train if cal_hash(r[0])]
    # Split OOS training for optional supervised fit and calibration.
    ot=rows('oos_train');of=[r for r in ot if not cal_hash(r[0])];oc=[r for r in ot if cal_hash(r[0])]
    dev=rows('val');od=rows('oos_val')
    labels=sorted({r[1] for r in fit})
    assert len(labels)==150 and all(r[1]=='oos' for r in ot+od)
    assert len(fit)>=10000 and len(cal)>=2000 and len(dev)>=2000 and len(oc)>=10 and len(od)>=50
    assert not set(r[0] for r in fit+of)&set(r[0] for r in cal+oc+dev+od)
    emit(event='source_and_cohort',revision=REV,sha256=hashlib.sha256(raw).hexdigest(),license='CC BY 3.0',attribution='Larson et al., An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction (EMNLP 2019)',fit=len(fit),cal=len(cal),dev=len(dev),oos_fit=len(of),oos_cal=len(oc),oos_dev=len(od),test_used=False)
    # The OOS fit examples are excluded from the closed-set classifier.
    vector=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=100000,sublinear_tf=True))])
    x=vector.fit_transform([r[0] for r in fit])
    clf=LogisticRegression(C=8,max_iter=250,random_state=762)
    clf.fit(x,[r[1] for r in fit])
    binary=LogisticRegression(C=5,class_weight='balanced',max_iter=250,random_state=762)
    from scipy.sparse import vstack
    binary.fit(vstack([x,vector.transform([r[0] for r in of])]),np.r_[np.ones(len(fit)),np.zeros(len(of))])
    def outputs(rows):
        xx=vector.transform([r[0] for r in rows]);p=clf.predict_proba(xx);rank=np.sort(p,axis=1)
        return {'max_probability':rank[:,-1],'margin':rank[:,-1]-rank[:,-2],'supervised_oos':binary.predict_proba(xx)[:,1]},clf.classes_[p.argmax(1)]
    ca,cp=outputs(cal);co,_=outputs(oc);da,dp=outputs(dev);do,_=outputs(od)
    cy=np.array([r[1] for r in cal]);dy=np.array([r[1] for r in dev])
    def measure(y,p,s,o,t):
        accept=s>=t;false=o>=t
        return dict(id_coverage=float(accept.mean()),id_accepted_accuracy=float((y[accept]==p[accept]).mean()) if accept.any() else 0.,oos_recall=float((~false).mean()),oos_false_accept=float(false.mean()),id_accepted=int(accept.sum()),oos_count=len(o))
    for kind in ca:
        grid=np.unique(np.r_[0.,np.quantile(np.r_[ca[kind],co[kind]],np.linspace(0,1,201)),1.000001])
        cand=[(float(t),measure(cy,cp,ca[kind],co[kind],t)) for t in grid]
        ok=[(t,q) for t,q in cand if q['id_coverage']>=.65 and q['id_accepted_accuracy']>=.90 and q['oos_recall']>=.80]
        t,q=max(ok,key=lambda x:x[1]['id_coverage']) if ok else (1.000001,measure(cy,cp,ca[kind],co[kind],1.000001))
        d=measure(dy,dp,da[kind],do[kind],t)
        auc=float(roc_auc_score(np.r_[np.ones(len(dev)),np.zeros(len(od))],np.r_[da[kind],do[kind]]))
        emit(experiment='v8_clinc_oos',method=kind,threshold=t,cal=q,dev=d,dev_auroc=auc,closed_set_dev_accuracy=float(accuracy_score(dy,dp)),quality_gate_pass=bool(ok and d['id_coverage']>=.65 and d['id_accepted_accuracy']>=.90 and d['oos_recall']>=.80),scope='English CLINC taxonomy only; small OOS calibration, no learner-domain or Turkish claim',release_eligible=False)
if __name__=='__main__':run()
