"""Official MASSIVE 1.1 archive: bilingual full training, no test training.
Public research only. Verify archive license, bounds, source hash, and grouped IDs.
"""
import os,argparse,hashlib,json,pathlib,tarfile,tempfile,urllib.request,unicodedata,collections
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
                rows[s].append((r['utt'],r['intent'],lang,key,str(r['id'])))
    assert not ids['train']&ids['dev'],'parallel ID leakage'
    rows['dev']=[r for r in rows['dev'] if r[3] not in seen['train']]
    assert len(rows['train'])>=20000 and len(rows['dev'])>=3000
    emit(event='massive_official_intake',source=URL,sha256=h.hexdigest(),bytes=n,license='CC BY 4.0',attribution='Amazon.com Inc. or affiliates; MASSIVE 1.1, SLURP text CC BY 4.0',counts={s:len(v) for s,v in rows.items()},test_used=False)
    return rows
def train(rows):
    import torch
    from torch import nn
    from transformers import AutoModel,AutoTokenizer
    from huggingface_hub import HfApi,hf_hub_download
    from v7_source_intake import license_of,digest
    from sklearn.metrics import accuracy_score,f1_score,classification_report
    torch.set_num_threads(2);torch.manual_seed(762)
    epochs=12
    depth=int(os.environ.get('WQ_INTENT_DEPTH','8'))
    assert depth in (6,8)
    rng=np.random.default_rng(762)
    # Shared original IDs keep translations together in the internal calibration split.
    def is_cal(r):return int(hashlib.sha256(r[4].encode()).hexdigest()[:8],16)%10==0
    a=[r for r in rows['train'] if not is_cal(r)];cal=[r for r in rows['train'] if is_cal(r)];dev=rows['dev']
    assert not ({r[4] for r in a}&{r[4] for r in cal})
    labels=sorted({r[1] for r in a});index={v:i for i,v in enumerate(labels)}
    assert len(labels)==60 and set(r[1] for r in cal)==set(labels)
    assert len(a)>=18000 and len(cal)>=1500
    api=HfApi(token=False);repo='intfloat/multilingual-e5-small';m=api.model_info(repo,revision='614241f622f53c4eeff9890bdc4f31cfecc418b3',files_metadata=True)
    assert license_of(m)=='mit' and not m.gated and not m.private
    specs={x.rfilename:x for x in m.siblings};paths={}
    for n in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model'):
        if n not in specs:continue
        s=specs[n];assert isinstance(s.size,int) and 0<s.size<=512*1024**2
        p=pathlib.Path(hf_hub_download(repo,n,revision=m.sha,token=False));assert p.stat().st_size==s.size
        if s.lfs:assert digest(p)==s.lfs.sha256
        else:
            raw=p.read_bytes();assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==s.blob_id
        paths[n]=p
    assert 'model.safetensors' in paths and 'config.json' in paths
    tok=AutoTokenizer.from_pretrained(paths['config.json'].parent,local_files_only=True,trust_remote_code=False)
    enc=AutoModel.from_pretrained(paths['config.json'].parent,local_files_only=True,trust_remote_code=False,use_safetensors=True)
    for p in enc.parameters():p.requires_grad=False
    for layer in enc.encoder.layer[-depth:]:
        for p in layer.parameters():p.requires_grad=True
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.enc=enc;self.head=nn.Linear(enc.config.hidden_size,len(labels))
        def forward(self,b):
            h=self.enc(**b).last_hidden_state;w=b.attention_mask.unsqueeze(-1)
            pooled=(h*w).sum(1)/w.sum(1).clamp(min=1)
            return self.head(pooled),nn.functional.normalize(pooled,dim=-1)
    net=Net()
    opt=torch.optim.AdamW([{'params':[p for p in enc.parameters() if p.requires_grad],'lr':3e-5},{'params':net.head.parameters(),'lr':3e-4}],weight_decay=.01)
    def batch(rows):
        return tok(['query: '+r[0] for r in rows],padding=True,truncation=True,max_length=64,return_tensors='pt'),torch.tensor([index[r[1]] for r in rows])
    def predict(rows):
        net.eval();logits=[];ys=[]
        with torch.inference_mode():
            for i in range(0,len(rows),64):
                x,y=batch(rows[i:i+64]);logits.append(net(x)[0]);ys.extend(y.tolist())
        return torch.cat(logits),np.array(ys)
    emit(event='intent_training_cohort',revision=m.sha,train=len(a),cal=len(cal),dev=len(dev),classes=len(labels),test_used=False)
    counts=np.bincount([index[r[1]] for r in a],minlength=len(labels))
    weights=torch.tensor(np.clip((counts.mean()/counts)**.5,.5,3),dtype=torch.float32)
    from transformers import get_linear_schedule_with_warmup
    steps=epochs*((len({r[4] for r in a})+15)//16)
    scheduler=get_linear_schedule_with_warmup(opt,int(steps*.08),steps)
    best_score=-1.;best_state=None;best_epoch=0
    # Keep original translation pairs together without accessing validation IDs.
    by_id=collections.defaultdict(list)
    for row in a:by_id[row[4]].append(row)
    pairs=[v for _,v in sorted(by_id.items())]
    assert all(len(v)<=2 for v in pairs)
    for ep in range(epochs):
        net.train();total=0.;order=rng.permutation(len(pairs))
        for i in range(0,len(order),16):
            selected=[pairs[j] for j in order[i:i+16]]
            batch_rows=[r for pair in selected for r in pair]
            x,y=batch(batch_rows);logits,embedding=net(x)
            ce=nn.functional.cross_entropy(logits,y,weight=weights)
            pos=[];at=0
            for pair in selected:
                if len(pair)==2 and pair[0][1]==pair[1][1] and pair[0][2]!=pair[1][2]:pos.append(1-(embedding[at]*embedding[at+1]).sum())
                at+=len(pair)
            alignment=torch.stack(pos).mean() if pos else ce*0
            loss=ce+.2*alignment;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();scheduler.step();total+=float(loss.detach())*len(y)
            if i and i%2048==0:emit(event='intent_train_progress',epoch=ep+1,pair_groups=i,total=len(pairs))
        z,y=predict(cal);pred=z.argmax(1).numpy()
        emit(event='intent_epoch',epoch=ep+1,loss=total/len(a),cal_accuracy=float(accuracy_score(y,pred)),cal_macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)))
        mf=float(f1_score(y,pred,average='macro',zero_division=0))
        if mf>best_score:
            best_score=mf;best_epoch=ep+1
            best_state={n:p.detach().cpu().clone() for n,p in net.named_parameters() if p.requires_grad}
    assert best_state is not None
    with torch.no_grad():
        for n,p in net.named_parameters():
            if n in best_state:p.copy_(best_state[n])
    cz,cy=predict(cal);dz,dy=predict(dev)
    # Fit temperature on calibration only, and choose selective threshold there.
    temps=np.linspace(.5,3,51)
    temp=float(min(temps,key=lambda t:float(nn.functional.cross_entropy(cz/float(t),torch.tensor(cy)))))
    cp=(cz/temp).softmax(-1).numpy();dp=(dz/temp).softmax(-1).numpy()
    def select(y,p,t):
        ok=p.max(1)>=t;pred=p.argmax(1)
        return dict(coverage=float(ok.mean()),accuracy=float((pred[ok]==y[ok]).mean()) if ok.any() else 0.,accepted=int(ok.sum()))
    options=[(float(t),select(cy,cp,t)) for t in np.arange(.3,1,.01)]
    langs=np.array([r[2] for r in cal]);devlangs=np.array([r[2] for r in dev])
    def per_language(y,p,t,ls):
        return {l:select(y[ls==l],p[ls==l],t) for l in ('en-US','tr-TR')}
    passed=[(t,r) for t,r in options if r['accuracy']>=.95 and r['coverage']>=.5 and all(q['accuracy']>=.95 and q['coverage']>=.5 for q in per_language(cy,cp,t,langs).values())]
    threshold,cr=max(passed,key=lambda x:x[1]['coverage']) if passed else (1.01,select(cy,cp,1.01))
    dr=select(dy,dp,threshold);pred=dp.argmax(1)
    emit(event='dev_class_metrics',metrics=classification_report(dy,pred,labels=list(range(len(labels))),target_names=labels,output_dict=True,zero_division=0))
    emit(experiment='v9_intent_e5_parallel_alignment',train=len(a),cal_records=len(cal),dev_records=len(dev),epochs=epochs,depth=depth,best_epoch=best_epoch,classes=len(labels),alignment_weight=.2,accuracy=float(accuracy_score(dy,pred)),macro_f1=float(f1_score(dy,pred,average='macro',zero_division=0)),temperature=temp,threshold=threshold,cal_selective=cr,dev_selective=dr,cal_by_language=per_language(cy,cp,threshold,langs),dev_by_language=per_language(dy,dp,threshold,devlangs),quality_gate_pass=bool(passed and dr['accuracy']>=.95 and dr['coverage']>=.5 and all(q['accuracy']>=.95 and q['coverage']>=.5 for q in per_language(dy,dp,threshold,devlangs).values())),languages={l:dict(records=sum(r[2]==l for r in dev),accuracy=float(np.mean(pred[np.array([r[2]==l for r in dev])]==dy[np.array([r[2]==l for r in dev])]))) for l in ('en-US','tr-TR')},scope='MASSIVE general assistant intent only; selective classification is not OOS detection; no Lena human domain validation or model export',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:train(get(w))
