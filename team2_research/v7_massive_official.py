"""Official MASSIVE 1.1 archive: bilingual full training, no test training.
Public research only. Verify archive license, bounds, source hash, and grouped IDs.
"""
import argparse,hashlib,json,pathlib,tarfile,tempfile,urllib.request,unicodedata,collections
import numpy as np
URL='https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz'
CAP=512*1024**2
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def get(work):
    p=pathlib.Path(work)/'massive.tar.gz';h=hashlib.sha256();n=0
    with urllib.request.urlopen(URL,timeout=90) as r, p.open('wb') as f:
        assert r.geturl()==URL,'unexpected source redirect'
        while True:
            b=r.read(1024**2)
            if not b:break
            n+=len(b);assert n<=CAP,'download cap';h.update(b);f.write(b)
    rows={'train':[],'dev':[]};ids={s:set() for s in rows};seen={s:set() for s in rows}
    with tarfile.open(p,'r:gz') as t:
        names={};total=0
        for m in t:
            name=m.name.removeprefix('./')
            assert not pathlib.PurePosixPath(name).is_absolute() and '..' not in pathlib.PurePosixPath(name).parts
            if not m.isfile():continue
            total+=m.size;assert total<=2*1024**3
            assert name not in names;names[name]=m
        def read(name,cap):
            m=names[name];assert 0<m.size<=cap
            with t.extractfile(m) as f:return f.read().decode('utf-8')
        license=read('1.1/LICENSE',128*1024)
        assert 'Creative Commons' in license and ('Attribution 4.0 International' in license or 'Attribution 4.0' in license),'source license mismatch'
        for lang in ('en-US','tr-TR'):
            for line in read('1.1/data/'+lang+'.jsonl',64*1024**2).splitlines():
                if not line.strip():continue
                r=json.loads(line);s=r['partition']
                if s not in rows:continue
                assert r['locale']==lang
                key=(lang,unicodedata.normalize('NFKC',r['utt']).casefold().strip())
                if not key[1] or key in seen[s]:continue
                seen[s].add(key);ids[s].add(str(r['id']))
                rows[s].append((r['utt'],r['intent'],lang,key))
    assert not ids['train']&ids['dev'],'parallel ID leakage'
    rows['dev']=[r for r in rows['dev'] if r[3] not in seen['train']]
    assert len(rows['train'])>=20000 and len(rows['dev'])>=3000
    emit(event='massive_official_intake',source=URL,sha256=h.hexdigest(),bytes=n,license='CC BY 4.0',attribution='Amazon.com Inc. or affiliates; MASSIVE 1.1, SLURP text CC BY 4.0',counts={s:len(v) for s,v in rows.items()},test_used=False)
    return rows
def train(rows,track):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion,make_pipeline
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import accuracy_score,f1_score
    a,b=rows['train'],rows['dev'];y=np.array([r[1] for r in b])
    if track=='tfidf':
        model=make_pipeline(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=150000))]),SGDClassifier(loss='log_loss',class_weight='balanced',max_iter=50,random_state=762))
        model.fit([r[0] for r in a],[r[1] for r in a]);pred=model.predict([r[0] for r in b])
    else:
        import torch
        from transformers import AutoModel,AutoTokenizer
        from huggingface_hub import HfApi,hf_hub_download
        from v7_source_intake import license_of,digest
        from sklearn.linear_model import LogisticRegression
        api=HfApi(token=False);repo='intfloat/multilingual-e5-small';m=api.model_info(repo,files_metadata=True)
        assert license_of(m)=='mit' and not m.gated and not m.private
        specs={x.rfilename:x for x in m.siblings}
        names=[n for n in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model') if n in specs]
        assert 'model.safetensors' in names and 'config.json' in names
        paths={}
        for n in names:
            s=specs[n];assert isinstance(s.size,int) and 0<s.size<=512*1024**2
            p=pathlib.Path(hf_hub_download(repo,n,revision=m.sha,token=False));assert p.stat().st_size==s.size
            if s.lfs:assert digest(p)==s.lfs.sha256
            else:
                raw=p.read_bytes();assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==s.blob_id
            paths[n]=p
        tok=AutoTokenizer.from_pretrained(paths['config.json'].parent,local_files_only=True,trust_remote_code=False)
        enc=AutoModel.from_pretrained(paths['config.json'].parent,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
        torch.set_num_threads(2)
        def embed(items):
            z=[]
            with torch.inference_mode():
                for i in range(0,len(items),64):
                    batch=tok(['query: '+r[0] for r in items[i:i+64]],padding=True,truncation=True,max_length=64,return_tensors='pt')
                    x=enc(**batch).last_hidden_state;w=batch.attention_mask.unsqueeze(-1)
                    z.append(torch.nn.functional.normalize((x*w).sum(1)/w.sum(1).clamp(min=1),dim=1).numpy())
                    if i%4096==0:emit(event='e5_encoding',records=i,total=len(items))
            return np.concatenate(z)
        x,z=embed(a),embed(b);model=LogisticRegression(max_iter=300,C=10,class_weight='balanced',random_state=762)
        model.fit(x,[r[1] for r in a]);pred=model.predict(z)
        emit(event='e5_model_revision',revision=m.sha)
    emit(experiment='v7_massive_official_'+track,train=len(a),dev=len(b),classes=len(set(r[1] for r in a)),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),languages={l:dict(records=sum(r[2]==l for r in b),accuracy=float(np.mean(pred[np.array([r[2]==l for r in b])]==y[np.array([r[2]==l for r in b])]))) for l in ('en-US','tr-TR')},scope='general assistant intents; no Lena domain acceptance',release_eligible=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('track',choices=['tfidf','e5']);v=a.parse_args()
    with tempfile.TemporaryDirectory() as w:train(get(w),v.track)
