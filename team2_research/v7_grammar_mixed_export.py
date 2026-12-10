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
    for layer in enc.encoder.layer[-2:]:
        for p in layer.parameters():p.requires_grad=True
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.enc=enc;self.token=nn.Linear(enc.config.hidden_size,3);self.sentence=nn.Linear(enc.config.hidden_size,1)
        def forward(self,x,m):
            h=self.enc(input_ids=x,attention_mask=m).last_hidden_state
            return self.token(h),self.sentence(h[:,0]).squeeze(-1)
    net=Net()
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=3e-5,weight_decay=.01)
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
    for ep in range(2):
        net.train();total=0.
        order=rng.permutation(len(aa))
        for k in range(0,len(order),24):
            x,m,t,y=batch([aa[i] for i in order[k:k+24]])
            z,s=net(x,m)
            loss=nn.functional.cross_entropy(z.reshape(-1,3),t.flatten(),ignore_index=-100,weight=weights)+nn.functional.binary_cross_entropy_with_logits(s,y)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();total+=float(loss.detach())*len(y)
            if k and k%2400==0:emit(event='token_epoch_progress',epoch=ep+1,records=k)
        cy,cp,ct,cpr=predict(cc)
        emit(event='token_epoch',epoch=ep+1,train_loss=total/len(aa),cal_sentence=score(cy,cp,.5),cal_token=score(ct>0,1-cpr[:,0],.5))
    cy,cp,ct,cpr=predict(cc);dy,dp,dt,dpr=predict(dd)
    sentence_result=None
    for name,ay,ap,by,bp in [('sentence',cy,cp,dy,dp),('token_edit_anchor',ct>0,1-cpr[:,0],dt>0,1-dpr[:,0]),('insertion_anchor',ct==2,cpr[:,2],dt==2,dpr[:,2])]:
        grid=[(float(t),score(ay,ap,t)) for t in np.r_[np.arange(.5,1,.01),.995]]
        ok=[(t,r) for t,r in grid if r['precision']>=.95 and r['recall']>=.5 and r['confusion'][1][1]>=15]
        t,cr=max(ok,key=lambda q:q[1]['recall']) if ok else (1.01,score(ay,ap,1.01))
        dr=score(by,bp,t)
        emit(experiment='v7_grammar_joint_'+name,threshold=t,cal=cr,dev=dr,dev_at_half=score(by,bp,.5),quality_gate_pass=bool(ok and dr['precision']>=.95 and dr['recall']>=.5),scope='synthetic normalized error location, not verbatim learner speech or correction generation; no official test',release_eligible=False)
        if name=='sentence':
            sentence_result=dict(threshold=t,cal=cr,dev=dr,passed=bool(ok and dr['precision']>=.95 and dr['recall']>=.5))
    assert sentence_result and sentence_result['passed'],'reproduction did not meet sentence gate; no package'
    # Research-only trainable delta: immutable upstream base revision is mandatory to reconstruct.
    from safetensors.torch import save_file
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    save_file({n:p.detach().cpu().contiguous() for n,p in net.named_parameters() if p.requires_grad},str(out/'trainable_delta.safetensors'))
    for n in ('config.json','tokenizer.json','vocab.json','merges.txt'):
        shutil.copyfile(paths[n],out/n)
    shutil.copyfile(attribution,out/'LAPSUS_ATTRIBUTION.md');shutil.copyfile(dataset_card,out/'LAPSUS_README.md')
    # Do not export the unsuccessful token correction head as a product capability.
    import onnx,onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic,QuantType
    class SentenceOnly(nn.Module):
        def __init__(self,net):
            super().__init__();self.enc=net.enc;self.sentence=net.sentence
        def forward(self,input_ids,attention_mask):
            h=self.enc(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
            return self.sentence(h[:,0]).squeeze(-1)
    wrapper=SentenceOnly(net).eval()
    example=batch(aa[:4]);fp=pathlib.Path(work)/'sentence_fp32.onnx';qp=out/'sentence_int8.onnx'
    torch.onnx.export(wrapper,(example[0],example[1]),str(fp),input_names=['input_ids','attention_mask'],output_names=['logits'],dynamic_axes={'input_ids':{0:'batch',1:'length'},'attention_mask':{0:'batch',1:'length'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
    onnx.checker.check_model(str(fp))
    so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
    def exported(rows,session):
        ps=[];ys=[];lat=[]
        for i in range(0,len(rows),16):
            x,m,_,y=batch(rows[i:i+16]);t0=time.perf_counter()
            z=np.asarray(session.run(['logits'],{'input_ids':x.numpy(),'attention_mask':m.numpy()})[0]).reshape(-1)
            assert len(z)==len(y) and np.isfinite(z).all()
            ps.extend((1/(1+np.exp(-np.clip(z,-80,80)))).tolist());ys.extend(y.int().tolist());lat.append((time.perf_counter()-t0)*1000/len(y))
        return np.array(ys),np.array(ps),float(np.percentile(lat,95))
    t=sentence_result['threshold']
    session=ort.InferenceSession(str(fp),sess_options=so,providers=['CPUExecutionProvider'])
    yc,pc,lc=exported(cc,session);yd,pd,ld=exported(dd,session)
    assert np.array_equal(yc,cy) and np.array_equal(yd,dy)
    float_metrics=dict(cal=score(yc,pc,t),dev=score(yd,pd,t),max_probability_error=float(np.max(np.abs(pd-dp))),p95_batch_amortized_ms=ld)
    assert float_metrics['max_probability_error']<.002
    emit(experiment='v7_grammar_preserved_fp32',threshold=t,**float_metrics,release_eligible=False)
    del session
    common=dict(schema=2,scope='private research only; sentence detection, no learner acceptance or correction',release_eligible=False,base_model=repo,base_revision=meta.sha,base_license='MIT',dataset='morenolq/lapsus',dataset_revision=dataset_revision,dataset_license='CC BY 2.0; selected CC0 source text; attribution attached',normalization='NFKC then casefold then strip; max 96 tokens',training=dict(seed=762,epochs=2,train=len(aa),cal=len(cc),dev=len(dd)),sentence=sentence_result)
    def manifest(folder,**extra):
        obj=dict(common,**extra,files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(folder.iterdir()) if p.name!='manifest.json'})
        tmp=folder/'manifest.tmp';tmp.write_text(json.dumps(obj,sort_keys=True,indent=2),encoding='utf-8');tmp.replace(folder/'manifest.json')
    # Preserve the reconstructible trainable delta before attempting any quantization.
    manifest(out,kind='checkpoint',exports={'fp32':float_metrics})
    emit(status='CHECKPOINT_READY',bytes=sum(p.stat().st_size for p in out.iterdir()),release_eligible=False)
    model=onnx.load(str(fp),load_external_data=False)
    # Name matching must actually find the encoder layers; otherwise fail rather than
    # silently quantize a sensitive layer. Restrict to constant-weight MatMul/Gemm.
    initializers={x.name for x in model.graph.initializer}
    weighted=[n for n in model.graph.node if n.op_type in ('MatMul','Gemm') and len(n.input)>1 and n.input[1] in initializers]
    def layer(n):
        match=re.search(r'/layer[./](\d+)(?:/|$)',n.name)
        return int(match.group(1)) if match else None
    layers={layer(n) for n in weighted if layer(n) is not None}
    del model
    configs=[('all_channel',None,True)]
    if layers==set(range(12)):
        configs.extend([('keep_top2',[n.name for n in weighted if layer(n) is not None and layer(n)<10],True),('keep_edges',[n.name for n in weighted if layer(n) is not None and 1<=layer(n)<10],True)])
    else:
        emit(event='layerwise_quantization_skipped',reason='unexpected encoder node layout',layers=sorted(layers),weighted_nodes=len(weighted))
    quantdir=pathlib.Path(work)/'quant';quantdir.mkdir()
    candidates=[]
    base=sentence_result['cal']
    def gate(r,b):
        return r['precision']>=.95 and r['recall']>=.5 and r['precision']>=b['precision']-.02 and r['recall']>=b['recall']-.03
    for name,nodes,channel in configs:
        path=quantdir/(name+'.onnx')
        try:
            assert nodes is None or len(nodes)>0
            kw={} if nodes is None else {'nodes_to_quantize':nodes}
            quantize_dynamic(str(fp),str(path),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'],per_channel=channel,**kw)
            onnx.checker.check_model(str(path))
            session=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider'])
            yy,pp,lat=exported(cc,session);del session
            assert np.array_equal(yy,cy)
            opts=[(float(q),score(yy,pp,float(q))) for q in np.unique(np.r_[t,np.arange(.35,.951,.01),.975,.99])]
            ok=[(th,r) for th,r in opts if gate(r,base)]
            if ok:
                th,r=max(ok,key=lambda v:(v[1]['recall'],v[1]['precision']))
                candidates.append((name,path,th,r,lat))
                emit(experiment='v7_grammar_mixed_cal',variant=name,threshold=th,cal=r,bytes=path.stat().st_size,p95_batch_amortized_ms=lat,cal_gate=True)
            else:emit(experiment='v7_grammar_mixed_cal',variant=name,cal=score(yy,pp,t),cal_gate=False,bytes=path.stat().st_size)
        except Exception as e:
            emit(event='quantization_variant_failed',variant=name,error_type=type(e).__name__)
    if not candidates:
        emit(status='NO_CALIBRATION_CANDIDATE',release_eligible=False);return
    # Select only from calibration, by size then recall. Do not choose a new
    # variant or threshold after looking at development labels.
    name,path,th,cr,lat=min(candidates,key=lambda v:(v[1].stat().st_size,-v[3]['recall']))
    session=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider'])
    yy,pp,dl=exported(dd,session);del session
    assert np.array_equal(yy,dy)
    dr=score(yy,pp,th);passed=gate(dr,sentence_result['dev'])
    result=dict(variant=name,threshold=th,cal=cr,dev=dr,quality_gate_pass=passed,max_probability_error=float(np.max(np.abs(pp-dp))),p95_batch_amortized_ms=dl)
    emit(experiment='v7_grammar_mixed_selected',**result,scope='reused synthetic development benchmark; not independent learner test',release_eligible=False)
    if not passed:return
    mobile=pathlib.Path(os.environ['WQ_MOBILE_DIR']);mobile.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(path,mobile/'sentence_mixed_int8.onnx')
    for n in ('config.json','tokenizer.json','vocab.json','merges.txt','LAPSUS_ATTRIBUTION.md','LAPSUS_README.md'):
        shutil.copyfile(out/n,mobile/n)
    manifest(mobile,kind='mobile_candidate',exports={'fp32':float_metrics,'mixed':result})
    emit(status='MOBILE_CANDIDATE_READY',bytes=sum(p.stat().st_size for p in mobile.iterdir()),release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w,os.environ['WQ_EXPORT_DIR'])
