"""GrammarLab: joint token edit-anchor detection and sentence error detection.
Train only Lapsus train, split validation by clean sentence hash; official tests untouched.
Detection is not correction, and spoken disfluency is not a grammar error.
"""
import hashlib,json,pathlib,tempfile,collections,unicodedata,difflib,re,math,os,shutil,time
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from v7_source_intake import checked,license_of
def norm(t):return unicodedata.normalize('NFKC',t).casefold().strip()
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def run(work,out):
    import torch
    from transformers import AutoModel,AutoTokenizer
    from huggingface_hub import hf_hub_download
    from v7_source_intake import digest
    torch.set_num_threads(2);torch.manual_seed(762)
    from sklearn.pipeline import make_pipeline,FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix,classification_report
    api=HfApi(token=False);repo='morenolq/lapsus';dataset_meta=api.dataset_info(repo,revision='bd5067e0378baa131417cdfd5608bdd2be41d079',files_metadata=True)
    assert license_of(dataset_meta)=='cc-by-2.0' and not dataset_meta.private and not dataset_meta.gated
    dataset_revision=dataset_meta.sha
    assert dataset_revision=='bd5067e0378baa131417cdfd5608bdd2be41d079'
    files={s.rfilename:s for s in dataset_meta.siblings};card=checked(repo,dataset_meta.sha,files['README.md'],work).read_text()
    assert 'CC0' in card and 'Apache-2.0' in card
    attribution=checked(repo,dataset_meta.sha,files['ATTRIBUTION.md'],work)
    dataset_card=checked(repo,dataset_meta.sha,files['README.md'],work)
    rows={'train':[],'validation':[]};seen_ids=set();seen_text=set();seen_clean=set()
    for split in rows:
        fs=[s for s in dataset_meta.siblings if s.rfilename.startswith('en/') and pathlib.PurePosixPath(s.rfilename).name.startswith(split) and s.rfilename.endswith('.parquet') and isinstance(s.size,int) and 0<s.size<=32*1024**2]
        assert fs,split
        for s in fs:
            p=checked(repo,dataset_meta.sha,s,work)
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
    enc=AutoModel.from_pretrained(paths['config.json'].parent,local_files_only=True,trust_remote_code=False,use_safetensors=True)
    # Align original tokens to gold sentence. Missing-word edit is anchored to
    # the next original word, or the final word at end. Location, not correction.
    def labeled(row):
        a,c,binary,_=row
        am=list(re.finditer(r"\w+(?:['’]\w+)?|[^\w\s]",a));cm=list(re.finditer(r"\w+(?:['’]\w+)?|[^\w\s]",c))
        if not am or not cm:return None
        labels=[0]*len(am)
        for op,i,j,k,l in difflib.SequenceMatcher(None,[v.group() for v in am],[v.group() for v in cm],autojunk=False).get_opcodes():
            if op=='equal':continue
            if i==j:labels[min(i,len(am)-1)]=2
            else:
                for z in range(i,j):labels[z]=1
        b=tok(a,return_offsets_mapping=True,truncation=False)
        if len(b['input_ids'])>96:return None
        target=[]
        for st,en in b['offset_mapping']:
            matches=[i for i,m in enumerate(am) if st<m.end() and en>m.start()] if en>st else []
            target.append(max([labels[i] for i in matches]) if matches else -100)
        if int(any(v>0 for v in target))!=int(binary):return None
        return (b['input_ids'],target,int(binary))
    aa,cc,dd=([v for r in z if (v:=labeled(r)) is not None] for z in (a,cal,dev))
    assert len(aa)>=8000 and min(len(cc),len(dd))>=300
    emit(event='token_training_cohort',train=len(aa),cal_records=len(cc),dev_records=len(dd),model_revision=meta.sha,data_revision=dataset_revision)
    from torch import nn
    rng=np.random.default_rng(762)
    # Freeze lower encoder layers; train top two, token head and sentence head.
    for p in enc.parameters():p.requires_grad=False
    for layer in enc.encoder.layer[-4:]:
        for p in layer.parameters():p.requires_grad=True
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.enc=enc;self.token=nn.Linear(enc.config.hidden_size,3);self.sentence=nn.Linear(enc.config.hidden_size,1)
        def forward(self,x,m):
            h=self.enc(input_ids=x,attention_mask=m).last_hidden_state
            return self.token(h),self.sentence(h[:,0]).squeeze(-1)
    net=Net()
    opt=torch.optim.AdamW([{'params':[p for p in enc.parameters() if p.requires_grad],'lr':2e-5},{'params':list(net.token.parameters())+list(net.sentence.parameters()),'lr':2e-4}],weight_decay=.01)
    def batch(rows):
        n=max(len(v[0]) for v in rows);x=torch.full((len(rows),n),tok.pad_token_id,dtype=torch.long);m=torch.zeros_like(x);t=torch.full_like(x,-100)
        for i,(ids,labels,_) in enumerate(rows):
            x[i,:len(ids)]=torch.tensor(ids);m[i,:len(ids)]=1;t[i,:len(ids)]=torch.tensor(labels)
        return x,m,t,torch.tensor([r[2] for r in rows],dtype=torch.float32)
    def predict(rows):
        net.eval();ys=[];ps=[];ts=[];tp=[]
        with torch.inference_mode():
            for i in range(0,len(rows),32):
                x,m,t,y=batch(rows[i:i+32]);logits,s=net(x,m)
                ys.extend(y.int().tolist());ps.extend(torch.sigmoid(s).tolist())
                keep=t!=-100;ts.extend(t[keep].tolist());tp.extend(logits.softmax(-1)[keep].tolist())
        return np.asarray(ys),np.asarray(ps),np.asarray(ts),np.asarray(tp)
    from sklearn.metrics import confusion_matrix
    def score(y,p,t):
        tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
        return dict(precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),false_positive=fp/max(1,fp+tn),confusion=[[tn,fp],[fn,tp]])
    counts=collections.Counter(v for _,lab,_ in aa for v in lab if v>=0)
    assert all(counts[i]>0 for i in range(3))
    weights=torch.tensor([min(8.,math.sqrt(counts[0]/counts[i])) for i in range(3)],dtype=torch.float32)
    from transformers import get_linear_schedule_with_warmup
    steps=5*((len(aa)+23)//24)
    scheduler=get_linear_schedule_with_warmup(opt,int(steps*.08),steps)
    best=None;best_key=(-1.,-1.);best_epoch=0
    for ep in range(5):
        net.train();total=0.
        order=rng.permutation(len(aa))
        for k in range(0,len(order),24):
            x,m,t,y=batch([aa[i] for i in order[k:k+24]])
            z,s=net(x,m)
            loss=2*nn.functional.cross_entropy(z.reshape(-1,3),t.flatten(),ignore_index=-100,weight=weights)+nn.functional.binary_cross_entropy_with_logits(s,y)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();scheduler.step();total+=float(loss.detach())*len(y)
            if k and k%2400==0:emit(event='token_epoch_progress',epoch=ep+1,records=k)
        cy,cp,ct,cpr=predict(cc)
        emit(event='token_epoch',epoch=ep+1,train_loss=total/len(aa),cal_sentence=score(cy,cp,.5),cal_token=score(ct>0,1-cpr[:,0],.5))
        from sklearn.metrics import average_precision_score
        edit_ap=float(average_precision_score(ct>0,1-cpr[:,0]));insert_ap=float(average_precision_score(ct==2,cpr[:,2]))
        key=((edit_ap+insert_ap)/2,float(average_precision_score(cy,cp)))
        emit(event='anchor_cal_ap',epoch=ep+1,edit_ap=edit_ap,insertion_ap=insert_ap)
        if key>best_key:
            best_key=key;best_epoch=ep+1;best={n:p.detach().cpu().clone() for n,p in net.named_parameters() if p.requires_grad}
    assert best is not None
    with torch.no_grad():
        for n,p in net.named_parameters():
            if n in best:p.copy_(best[n])
    emit(event='selected_checkpoint',epoch=best_epoch,cal_anchor_mean_ap=best_key[0])
    cy,cp,ct,cpr=predict(cc);dy,dp,dt,dpr=predict(dd)
    sentence_result=None
    for name,ay,ap,by,bp in [('sentence',cy,cp,dy,dp),('token_edit_anchor',ct>0,1-cpr[:,0],dt>0,1-dpr[:,0]),('insertion_anchor',ct==2,cpr[:,2],dt==2,dpr[:,2])]:
        grid=[(float(t),score(ay,ap,t)) for t in np.r_[np.arange(.1,1,.01),.995]]
        ok=[(t,r) for t,r in grid if r['precision']>=.95 and r['recall']>=.5 and r['confusion'][1][1]>=15]
        t,cr=max(ok,key=lambda q:q[1]['recall']) if ok else (1.01,score(ay,ap,1.01))
        dr=score(by,bp,t)
        emit(experiment='v8_grammar_anchor_'+name,threshold=t,cal=cr,dev=dr,dev_at_half=score(by,bp,.5),quality_gate_pass=bool(ok and dr['precision']>=.95 and dr['recall']>=.5),scope='synthetic normalized error location, not verbatim learner speech or correction generation; no official test',release_eligible=False)
        if name=='sentence':
            sentence_result=dict(threshold=t,cal=cr,dev=dr,passed=bool(ok and dr['precision']>=.95 and dr['recall']>=.5))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w,None)
