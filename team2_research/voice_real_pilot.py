"""Public, isolated Team 2 research. No private inputs, transcripts, audio or weights exported.
LibriSpeech CC BY 4.0 (Panayotov et al., 2015); CLINC150 CC BY 3.0 (Larson et al., 2019).
All results development only, never product acceptance. CPU one thread per job.
"""
import argparse, hashlib, io, json, os, pathlib, re, time, urllib.request, unittest
import numpy as np

SEEDS=(762,763,764)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()
def counts(y,p):
    y=np.asarray(y,dtype=bool);p=np.asarray(p,dtype=bool)
    assert y.shape==p.shape
    t,f,n,z=(int(np.sum(v)) for v in (y&p,~y&p,y&~p,~y&~p))
    return dict(tp=t,fp=f,fn=n,tn=z,precision=t/(t+f) if t+f else None,recall=t/(t+n) if t+n else None,f1=2*t/(2*t+f+n) if 2*t+f+n else None,far=f/(f+z) if f+z else None)
def tokens(s): return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+",s.lower())
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1): nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]
def split_guard(groups):
    seen=set()
    for group in groups:
        if seen.intersection(group): raise ValueError('split leakage')
        seen.update(group)
def download(url,path):
    with urllib.request.urlopen(url,timeout=90) as r,open(path,'wb') as f:
        while (block:=r.read(1048576)): f.write(block)
    return digest(path)
def out(row): print(json.dumps(row,allow_nan=False),flush=True)
def license_is(value, expected):
    return value == expected or (isinstance(value,(list,tuple)) and list(value)==[expected])
def speech(work,cfg):
    import pyarrow.parquet as pq
    import soundfile as sf
    import webrtcvad
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download, HfApi, snapshot_download
    from faster_whisper import WhisperModel
    source='openslr/librispeech_asr';rev=cfg['librispeech_revision']
    api=HfApi(); info=api.dataset_info(source,revision=rev,files_metadata=True)
    out(dict(experiment='source_preflight',revision=info.sha,license=info.card_data.license))
    assert info.sha==rev and license_is(info.card_data.license,'cc-by-4.0')
    name='clean/validation/0000.parquet'
    spec=next(x for x in info.siblings if x.rfilename==name)
    path=hf_hub_download(source,name,repo_type='dataset',revision=rev,cache_dir=work)
    sha=digest(path)
    assert spec.lfs and sha==spec.lfs.sha256
    groups={}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16,columns=['audio','text','speaker_id','id']):
        for r in batch.to_pylist():
            sid=str(r['speaker_id'])
            if len(groups.setdefault(sid,[]))>=4: continue
            x,sr=sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32')
            if sr!=16000 or x.ndim!=1 or not 1.0<=len(x)/sr<=10: continue
            groups[sid].append((x,tokens(r['text']),hashlib.sha256(r['audio']['bytes']).hexdigest()))
    eligible=sorted(k for k,v in groups.items() if len(v)>=4)
    if len(eligible)<6: raise ValueError('insufficient speakers')
    selected=np.random.default_rng(SEEDS[0]).permutation(eligible)[:6].tolist()
    cal=[r for k in selected[:3] for r in groups[k]];dev=[r for k in selected[3:] for r in groups[k]]
    split_guard([set(selected[:3]),set(selected[3:])]);split_guard([{r[2] for r in cal},{r[2] for r in dev}])
    out(dict(experiment='cohort',source=source,revision=rev,sha256=sha,cal_speakers=3,dev_speakers=3,cal_clips=len(cal),dev_clips=len(dev),scope='native read speech, reused development corpus; no L2 or verbatim free-dialogue claim'))
    # Real human audio with artificial noise and known negative padding. Positive region is weak, not frame gold.
    silero=work/'silero.onnx'
    model_hash=download(cfg['silero_url'],silero)
    if model_hash!=cfg['silero_sha256']: raise ValueError('Silero checksum mismatch')
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(silero),sess_options=opts,providers=['CPUExecutionProvider'])
    def make_cases(rows,seed):
        rng=np.random.default_rng(seed)
        for x,_,_ in rows:
            # 160 ms common grid (8 WebRTC 20 ms / 5 Silero 32 ms); ignore within-clip pauses as unlabelled.
            pad=10240; n=(len(x)//2560)*2560; x=x[:n]
            if not n: continue
            for snr in (None,0,10):
                y=np.pad(x,(pad,pad))
                if snr is not None:
                    noise=rng.normal(size=len(y)).astype('float32')
                    y=y+noise*np.sqrt(np.mean(x*x)/np.mean(noise*noise))/(10**(snr/20))
                y=np.clip(y,-1,1).astype('float32')
                w=webrtcvad.Vad(2)
                wp=[w.is_speech(np.clip(y[i:i+320]*32768,-32768,32767).astype('<i2').tobytes(),16000) for i in range(0,len(y),320)]
                state=np.zeros((2,1,128),dtype='float32');context=np.zeros(64,dtype='float32');sp=[]
                for i in range(0,len(y),512):
                    frame=y[i:i+512]; inp=np.concatenate((context,frame))[None,:]
                    prob,state=session.run(None,{'input':inp,'state':state,'sr':np.array(16000,dtype='int64')})
                    sp.append(float(prob.item()));context=frame[-64:]
                # utterance interior only weak positive; 320ms boundary excluded.
                lab=np.r_[np.zeros(2),np.full(2,-1),np.ones(n//2560),np.full(2,-1),np.zeros(2)]
                yield snr,lab,np.asarray(wp).reshape(-1,8).mean(1),np.asarray(sp).reshape(-1,5).mean(1)
    c=list(make_cases(cal,763)); d=list(make_cases(dev,764))
    def vad_metrics(rows,kind,thr):
        labels=[];pred=[]
        for _,lab,w,s in rows:
            mask=lab>=0; labels.extend(lab[mask]);pred.extend(((w if kind=='webrtc' else s)>=thr)[mask])
        return counts(labels,pred)
    for kind,thresholds in [('webrtc',[.25,.5,.75]),('silero',[.3,.5,.7])]:
        t=max(thresholds,key=lambda z:vad_metrics(c,kind,z)['f1'] or 0)
        out(dict(experiment='vad_'+kind,threshold=t,cal=vad_metrics(c,kind,t),dev=vad_metrics(d,kind,t),by_snr={str(s):vad_metrics([r for r in d if r[0]==s],kind,t) for s in (None,0,10)},model_sha256=model_hash if kind=='silero' else None,scope='human read audio + synthetic white noise, weak region labels only'))
    # Freeze all candidate thresholds using calibration speakers only.
    from sklearn.linear_model import LogisticRegression
    def feature_rows(rows):
        return np.concatenate([np.column_stack([w,s,np.r_[0,w[:-1]],np.r_[0,s[:-1]]])[lab>=0] for _,lab,w,s in rows]),np.concatenate([lab[lab>=0] for _,lab,w,s in rows])
    cx,cy=feature_rows(c); clf=LogisticRegression(max_iter=200,random_state=762).fit(cx,cy)
    def predictions(w,s,kind,t):
        if kind=='and': return (w>=.25)&(s>=t)
        if kind=='hysteresis':
            active=False; result=[]
            for a,b in zip(w,s):
                active=bool((b>=t and a>=.25) or b>=.7 or (active and (b>=t/2 or a>=.5)))
                result.append(active)
            return np.array(result)
        if kind=='adaptive':
            # Causal disagreement-sensitive confirmation, not oracle SNR.
            return (s>=t)|((w>=.75)&(s>=t/2))
        return clf.predict_proba(np.column_stack([w,s,np.r_[0,w[:-1]],np.r_[0,s[:-1]]]))[:,1]>=t
    def hybrid_metrics(rows,kind,t):
        ys=[];ps=[]
        for _,lab,w,s in rows:
            mask=lab>=0;ys.extend(lab[mask]);ps.extend(predictions(w,s,kind,t)[mask])
        return counts(ys,ps)
    for kind in ['and','hysteresis','adaptive','logistic']:
        choices=[(t,hybrid_metrics(c,kind,t)) for t in (.2,.3,.4,.5,.6,.7,.8,.9)]
        # Prefer low false-alert rate, then recall; report if none meet ceiling.
        good=[(t,r) for t,r in choices if r['far']<=.05]
        t,r=max(good or choices,key=lambda z:z[1]['f1'] or 0)
        out(dict(experiment='vad_hybrid_'+kind,threshold=t,cal=r,cal_far_gate=bool(good),dev=hybrid_metrics(d,kind,t),by_snr={str(s):hybrid_metrics([row for row in d if row[0]==s],kind,t) for s in (None,0,10)},scope='same weak read-speech region development cohort; not frame gold or real-time device evidence'))
    selection={}
    for model_id in ['Systran/faster-whisper-tiny.en','Systran/faster-whisper-base.en']:
        try:
            revisions={'Systran/faster-whisper-tiny.en':'0d3d19a32d3338f10357c0889762bd8d64bbdeba','Systran/faster-whisper-base.en':'3d3d5dee26484f91867d81cb899cfcf72b96be6c'}
            meta=api.model_info(model_id,revision=revisions[model_id],files_metadata=True); assert license_is(meta.card_data.license,'mit')
            revision=meta.sha
            folder=snapshot_download(model_id,revision=revision,allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.*','preprocessor_config.json'],cache_dir=work)
            spec=next(x for x in meta.siblings if x.rfilename=='model.bin'); h=digest(pathlib.Path(folder)/'model.bin')
            assert spec.lfs and h==spec.lfs.sha256
            m=WhisperModel(folder,device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
            for beam in (1,5):
                for snr in (None,10):
                    errors=total=empty=0;ts=[];duration=0.;rng=np.random.default_rng(764)
                    for x,ref,_ in dev:
                        y=x.copy()
                        if snr is not None: y=np.clip(y+rng.normal(size=len(y)).astype('float32')*np.sqrt(np.mean(y*y)/10),-1,1)
                        start=time.perf_counter()
                        seg,_=m.transcribe(y,language='en',beam_size=beam,condition_on_previous_text=False,temperature=0.0)
                        hyp=tokens(' '.join(s.text for s in seg));ts.append(time.perf_counter()-start);duration+=len(y)/16000
                        errors+=distance(ref,hyp);total+=len(ref);empty+=not hyp
                    seg,_=m.transcribe(np.zeros(48000,dtype='float32'),language='en',beam_size=beam,condition_on_previous_text=False,temperature=0.0)
                    hallucination=bool(tokens(' '.join(s.text for s in seg)))
                    out(dict(experiment='asr',model=model_id,revision=revision,sha256=h,beam=beam,snr=snr,clips=len(dev),word_errors=errors,reference_words=total,read_transcript_wer=errors/total,empty=int(empty),silence_nonempty=hallucination,p95_ms=float(np.percentile(ts,95)*1000),rtf=sum(ts)/duration,scope='native read development only, not L2 spontaneous'))
            # Hard negatives are synthetic, with known absence of speech.
            rng=np.random.default_rng(764)
            negatives=[np.zeros(48000,dtype='float32')]
            for amp in (.001,.01,.05):
                for _ in range(3):
                    negatives.append((rng.normal(size=48000)*amp).astype('float32'))
            for freq in (100,440,1000):
                negatives.append((.03*np.sin(np.arange(48000)*2*np.pi*freq/16000)).astype('float32'))
            for use_vad in (False,True):
                false=words=0; times=[]
                for y in negatives:
                    start=time.perf_counter()
                    seg,_=m.transcribe(y,language='en',beam_size=1,condition_on_previous_text=False,temperature=0.0,vad_filter=use_vad)
                    hyp=tokens(' '.join(s.text for s in seg));false+=bool(hyp);words+=len(hyp);times.append(time.perf_counter()-start)
                errors=total=empty=0; positives=[];rng=np.random.default_rng(764)
                for x,ref,_ in dev:
                    for snr in (None,10):
                        y=x.copy()
                        if snr is not None: y=np.clip(y+rng.normal(size=len(y)).astype('float32')*np.sqrt(np.mean(y*y)/10),-1,1)
                        t=time.perf_counter()
                        seg,_=m.transcribe(y,language='en',beam_size=1,condition_on_previous_text=False,temperature=0.0,vad_filter=use_vad)
                        hyp=tokens(' '.join(s.text for s in seg));positives.append(time.perf_counter()-t)
                        errors+=distance(ref,hyp);total+=len(ref);empty+=not hyp
                out(dict(experiment='asr_silence_guard',model=model_id,vad_filter=use_vad,negative_cases=len(negatives),false_transcripts=int(false),false_words=words,positive_cases=len(positives),word_errors=errors,reference_words=total,wer=errors/total,empty=int(empty),p95_positive_ms=float(np.percentile(positives,95)*1000),scope='synthetic nonspeech and same native read development cohort; no echo/music or L2 claim'))
            selection[model_id]={}
            for split,rows in [('cal',cal),('dev',dev)]:
                estimates=[];rng=np.random.default_rng(765)
                for x,ref,_ in rows:
                    for snr in (None,10):
                        y=x.copy()
                        if snr is not None: y=np.clip(y+rng.normal(size=len(y)).astype('float32')*np.sqrt(np.mean(y*y)/10),-1,1)
                        start=time.perf_counter()
                        seg,_=m.transcribe(y,language='en',beam_size=1,condition_on_previous_text=False,temperature=0.0,vad_filter=True)
                        parts=list(seg); hyp=tokens(' '.join(p.text for p in parts))
                        estimates.append((distance(ref,hyp),len(ref),min((p.avg_logprob for p in parts),default=-100.),time.perf_counter()-start))
                selection[model_id][split]=estimates
            del m
        except Exception as e:
            out(dict(experiment='asr',model=model_id,status='FAILED',error_type=type(e).__name__));raise
    def cascade(split,threshold):
        a=selection['Systran/faster-whisper-tiny.en'][split];b=selection['Systran/faster-whisper-base.en'][split]
        total=errors=escalated=0;times=[]
        for tiny,base in zip(a,b):
            use_base=tiny[2]<threshold
            total+=tiny[1];errors+=(base if use_base else tiny)[0];escalated+=use_base
            times.append(tiny[3]+(base[3] if use_base else 0))
        return dict(wer=errors/total,word_errors=errors,reference_words=total,escalated=escalated,clips=len(a),p95_serial_compute_ms=float(np.percentile(times,95)*1000))
    candidates=[(t,cascade('cal',t)) for t in (-100.,-1.2,-.8,-.6,-.4,-.2,0.)]
    threshold,metric=min(candidates,key=lambda z:(z[1]['wer']+.05*z[1]['escalated']/z[1]['clips'],z[1]['p95_serial_compute_ms']))
    out(dict(experiment='asr_selective_cascade',threshold=threshold,cal=metric,dev=cascade('dev',threshold),scope='native read; serial compute estimate, not live streaming latency'))
def intent(work,cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline, FeatureUnion
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    root='https://raw.githubusercontent.com/clinc/oos-eval/'+cfg['clinc_revision']+'/'
    lic=work/'LICENSE';download(root+'LICENSE',lic)
    if '3.0' not in lic.read_text(): raise ValueError('license not verified')
    path=work/'data.json';sha=download(root+'data/data_full.json',path)
    data=json.loads(path.read_text())
    fit=data['train'];cal=data['val']+data['oos_val'];dev=data['test']+data['oos_test']
    def norm(x): return ' '.join(tokens(x))
    seen=set()
    def clean(rows,previous):
        result=[];current=set()
        for x,y in rows:
            n=norm(x)
            if n and n not in previous and n not in current: result.append((x,y));current.add(n)
        previous.update(current);return result
    fit=clean(fit,seen);cal=clean(cal,seen);dev=clean(dev,seen)
    out(dict(experiment='intent_cohort',source='CLINC150',revision=cfg['clinc_revision'],sha256=sha,license='CC BY 3.0',fit=len(fit),cal=len(cal),dev=len(dev),scope='crowdsourced general assistant intent; not learner intent or speaker-disjoint data'))
    def eval_rows(rows,model,t):
        x,y=zip(*rows);p=model.predict_proba(x);labels=model.classes_[p.argmax(1)];accepted=p.max(1)>=t
        known=np.array(y)!='oos';correct=known&(labels==np.array(y));tp=int((accepted&correct).sum());fp=int((accepted&~correct).sum());fn=int(known.sum())-tp
        return dict(known=int(known.sum()),unknown=int((~known).sum()),tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(known.sum()),unknown_false_accept=int((accepted&~known).sum()),coverage=float(accepted.mean()),closed_macro_f1=float(f1_score(np.array(y)[known],labels[known],average='macro')))
    for seed in SEEDS:
        for analyzer,ngrams in [('word',(1,2)),('char_wb',(3,5)),('union',(1,2))]:
            features=(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=40000))]) if analyzer=='union' else TfidfVectorizer(analyzer=analyzer,ngram_range=ngrams,min_df=2,max_features=40000))
            m=make_pipeline(features,LogisticRegression(max_iter=300,random_state=seed,C=10))
            x,y=zip(*fit);start=time.monotonic();m.fit(x,y)
            candidates=[(t,eval_rows(cal,m,t)) for t in (.25,.4,.55,.7,.85,.95)]
            valid=[(t,r) for t,r in candidates if r['precision'] is not None and r['precision']>=.95 and r['tp']>=20]
            if not valid: out(dict(experiment='intent',seed=seed,analyzer=analyzer,status='REJECTED_CAL',cal=candidates));continue
            t,r=max(valid,key=lambda z:z[1]['recall'])
            out(dict(experiment='intent',seed=seed,analyzer=analyzer,threshold=t,cal=r,dev=eval_rows(dev,m,t),runtime_s=time.monotonic()-start,scope='generic OOS robustness only, not WordQuest teacher acceptance'))
    # Frozen semantic encoder, training only a small classifier on human text.
    import torch
    from huggingface_hub import HfApi,hf_hub_download
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(1)
    repo='sentence-transformers/all-MiniLM-L6-v2'
    meta=HfApi().model_info(repo,revision='b8903db39f65d93ae28d49a37c4f3fa90c5f94e0',files_metadata=True)
    assert license_is(meta.card_data.license,'apache-2.0')
    import hashlib
    required=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json']
    for name in required:
        spec=next(x for x in meta.siblings if x.rfilename==name)
        p=hf_hub_download(repo,name,revision=meta.sha,cache_dir=work)
        if spec.lfs: assert digest(p)==spec.lfs.sha256
        else:
            data=pathlib.Path(p).read_bytes(); assert hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()==spec.blob_id
    folder=str(pathlib.Path(p).parent)
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    encoder=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    def embed(rows):
        features=[]
        with torch.inference_mode():
            for i in range(0,len(rows),64):
                batch=tokenizer([r[0] for r in rows[i:i+64]],return_tensors='pt',padding=True,truncation=True,max_length=64)
                v=encoder(**batch).last_hidden_state;mask=batch['attention_mask'].unsqueeze(-1)
                v=(v*mask).sum(1)/mask.sum(1).clamp(min=1)
                features.append(torch.nn.functional.normalize(v,p=2,dim=1).numpy())
        return np.concatenate(features)
    train_x=embed(fit);cal_x=embed(cal);dev_x=embed(dev)
    m=LogisticRegression(C=20,max_iter=300,random_state=762).fit(train_x,[y for _,y in fit])
    def metrics(rows,x,t):
        p=m.predict_proba(x);labels=m.classes_[p.argmax(1)];accepted=p.max(1)>=t
        y=np.array([r[1] for r in rows]);known=y!='oos';correct=known&(labels==y)
        tp=int((accepted&correct).sum());fp=int((accepted&~correct).sum())
        return dict(tp=tp,fp=fp,fn=int(known.sum())-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(known.sum()),unknown_false_accept=int((accepted&~known).sum()),coverage=float(accepted.mean()))
    candidates=[(t,metrics(cal,cal_x,t)) for t in (.25,.4,.55,.7,.85,.95)]
    valid=[(t,r) for t,r in candidates if (r['precision'] or 0)>=.95 and r['tp']>=20]
    if valid:
        t,r=max(valid,key=lambda z:z[1]['recall'])
        out(dict(experiment='intent_semantic',revision=meta.sha,threshold=t,cal=r,dev=metrics(dev,dev_x,t),scope='CLINC150 generic human text, not learner-specific'))
    else: out(dict(experiment='intent_semantic',revision=meta.sha,status='REJECTED_CAL',cal=candidates))
class Test(unittest.TestCase):
    def test_license(self):
        self.assertTrue(license_is(['cc-by-4.0'],'cc-by-4.0')); self.assertFalse(license_is(['cc-by-nc-4.0'],'cc-by-4.0')); self.assertFalse(license_is(None,'cc-by-4.0'))
    def test_counts(self): self.assertEqual(counts([1,0,1],[1,1,0])['fn'],1)
    def test_empty(self): self.assertIsNone(counts([0],[0])['precision'])
    def test_distance(self): self.assertEqual(distance(tokens('he go'),tokens('he goes')),1)
    def test_guard(self):
        with self.assertRaises(ValueError): split_guard([{'a'},{'a'}])
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--track',choices=['speech','intent'],required=True);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test and not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Test)).wasSuccessful(): raise SystemExit(1)
    a.work.mkdir(parents=True,exist_ok=True);cfg=json.loads(a.config.read_text())
    out(dict(status='START',track=a.track,seed=list(SEEDS),release_eligible=False,script_sha256=digest(__file__)))
    globals()[a.track](a.work,cfg)
    out(dict(status='EXECUTION_COMPLETE',track=a.track,release_eligible=False))
if __name__=='__main__': main()
