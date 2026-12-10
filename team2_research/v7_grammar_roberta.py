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
    import torch
    from transformers import AutoModel,AutoTokenizer
    from huggingface_hub import hf_hub_download
    from v7_source_intake import digest
    torch.set_num_threads(2);torch.manual_seed(762)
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
    repo='FacebookAI/roberta-base';rev='e2da8e2f811d1448a5b465c236feacd80ffbac7b'
    meta=api.model_info(repo,revision=rev,files_metadata=True)
    assert license_of(meta)=='mit' and not meta.private and not meta.gated
    specs={x.rfilename:x for x in meta.siblings};paths={}
    for n in ('config.json','model.safetensors','tokenizer.json','vocab.json','merges.txt'):
        s=specs[n];assert isinstance(s.size,int) and 0<s.size<=600*1024**2
        p=pathlib.Path(hf_hub_download(repo,n,revision=meta.sha,token=False,cache_dir=work));assert p.stat().st_size==s.size
        if s.lfs:assert digest(p)==s.lfs.sha256
        else:
            raw=p.read_bytes();assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==s.blob_id
        paths[n]=p
    tok=AutoTokenizer.from_pretrained(paths['config.json'].parent,local_files_only=True,trust_remote_code=False)
    enc=AutoModel.from_pretrained(paths['config.json'].parent,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    def embed(items):
        z=[]
        with torch.inference_mode():
            for i in range(0,len(items),48):
                b=tok([r[0] for r in items[i:i+48]],padding=True,truncation=True,max_length=96,return_tensors='pt')
                h=enc(**b).last_hidden_state;w=b.attention_mask.unsqueeze(-1)
                z.append(torch.cat((h[:,0],(h*w).sum(1)/w.sum(1).clamp(min=1)),dim=1).numpy())
                if i%1920==0:emit(event='roberta_encoding',records=i,total=len(items))
        return np.concatenate(z)
    ax,cx,dx=embed(a),embed(cal),embed(dev)
    emit(event='roberta_frozen_revision',revision=meta.sha,records=len(a)+len(cal)+len(dev))
    def train(label,name):
        y=np.array([label(r) for r in a]);cy=np.array([label(r) for r in cal]);dy=np.array([label(r) for r in dev])
        assert len(set(y))==len(set(cy))==len(set(dy))==2
        model=LogisticRegression(C=1,max_iter=400,class_weight='balanced',random_state=762)
        model.fit(ax,y)
        cp=model.predict_proba(cx)[:,1];dp=model.predict_proba(dx)[:,1]
        def score(y,p,t):
            tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
            return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),false_positive=fp/max(1,fp+tn))
        candidates=[(float(t),score(cy,cp,t)) for t in np.r_[np.arange(.5,1,.025),.995]]
        ok=[(t,r) for t,r in candidates if r['precision']>=.95 and r['tp']>=15 and r['recall']>=.5]
        t,cr=max(ok,key=lambda z:z[1]['recall']) if ok else (1.01,score(cy,cp,1.01));dr=score(dy,dp,t)
        emit(experiment='v7_grammar_roberta_'+name,revision=m.sha,train=len(a),cal_records=len(cal),dev_records=len(dev),threshold=t,cal=cr,dev=dr,dev_at_half=score(dy,dp,.5),quality_gate_pass=bool(ok and dr['precision']>=.95 and dr['recall']>=.5),scope='frozen RoBERTa embeddings, supervised error heads; synthetic errors, not real learners or correction validation',release_eligible=False)
    train(lambda r:r[2],'detection')
    for i,n in enumerate(('word_order','missing_word','repeated_word','agreement','wrong_function_word')):
        train(lambda r,i=i:int(r[3][i]),n)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
