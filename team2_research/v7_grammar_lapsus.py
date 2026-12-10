"""GrammarLab: licensed English synthetic-error detection and conservative calibration.
Train only Lapsus train, split validation by clean sentence hash; official tests untouched.
Detection is not correction, and spoken disfluency is not a grammar error.
"""
import hashlib,json,pathlib,tempfile,collections,unicodedata
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from v7_source_intake import checked,license_of
def norm(t):return unicodedata.normalize('NFKC',t).casefold().strip()
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def run(work):
    from sklearn.pipeline import make_pipeline,FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix,classification_report
    api=HfApi(token=False);repo='morenolq/lapsus';m=api.dataset_info(repo,files_metadata=True)
    assert license_of(m)=='cc-by-2.0' and not m.private and not m.gated
    files={s.rfilename:s for s in m.siblings};card=checked(repo,m.sha,files['README.md'],work).read_text()
    assert 'CC0' in card and 'Apache-2.0' in card
    checked(repo,m.sha,files['ATTRIBUTION.md'],work)
    rows={'train':[],'validation':[]};seen_ids=set();seen_text=set();seen_clean=set()
    for split in rows:
        fs=[s for s in m.siblings if s.rfilename.startswith('en/') and pathlib.PurePosixPath(s.rfilename).name.startswith(split) and s.rfilename.endswith('.parquet') and isinstance(s.size,int) and 0<s.size<=32*1024**2]
        assert fs,split
        for s in fs:
            p=checked(repo,m.sha,s,work)
            for b in pq.ParquetFile(p).iter_batches(batch_size=512,columns=['lang','text','clean_text','binary','multilabel','source_id','license']):
                for r in b.to_pylist():
                    if r['lang']!='en' or r['license']!='CC0-1.0':continue
                    t,c=norm(r['text']),norm(r['clean_text']);id=str(r['source_id'])
                    if not t or not c or id in seen_ids or t in seen_text or c in seen_clean:continue
                    seen_ids.add(id);seen_text.add(t);seen_clean.add(c)
                    rows[split].append((t,c,int(r['binary']),tuple(r['multilabel'])))
    a=rows['train'];v=rows['validation']
    assert len(a)>=8000 and len(v)>=800
    cal=[r for r in v if int(hashlib.sha256(r[1].encode()).hexdigest()[:8],16)%2==0];dev=[r for r in v if r not in cal]
    assert min(len(cal),len(dev))>=300
    def vectorizer():return FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,3),min_df=2,max_features=100000)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=100000))])
    def train(label,name):
        y=np.array([label(r) for r in a]);cy=np.array([label(r) for r in cal]);dy=np.array([label(r) for r in dev])
        assert len(set(y))==len(set(cy))==len(set(dy))==2
        model=make_pipeline(vectorizer(),LogisticRegression(C=3,max_iter=400,class_weight='balanced',random_state=762))
        model.fit([r[0] for r in a],y)
        cp=model.predict_proba([r[0] for r in cal])[:,1];dp=model.predict_proba([r[0] for r in dev])[:,1]
        def score(y,p,t):
            tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
            return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),false_positive=fp/max(1,fp+tn))
        candidates=[(float(t),score(cy,cp,t)) for t in np.r_[np.arange(.5,1,.025),.995]]
        ok=[(t,r) for t,r in candidates if r['precision']>=.95 and r['tp']>=15 and r['recall']>=.5]
        t,cr=max(ok,key=lambda z:z[1]['recall']) if ok else (1.01,score(cy,cp,1.01));dr=score(dy,dp,t)
        emit(experiment='v7_grammar_lapsus_'+name,revision=m.sha,train=len(a),cal_records=len(cal),dev_records=len(dev),threshold=t,cal=cr,dev=dr,dev_at_half=score(dy,dp,.5),quality_gate_pass=bool(ok and dr['precision']>=.95 and dr['recall']>=.5),scope='synthetic errors, not real learners or correction validation',release_eligible=False)
    train(lambda r:r[2],'detection')
    for i,n in enumerate(('word_order','missing_word','repeated_word','agreement','wrong_function_word')):
        train(lambda r,i=i:int(r[3][i]),n)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
