"""Validate pinned Silero stateful ONNX ABI and upstream RoBERTa tokenizer contract.
Synthetic fixtures only; no claim of labeled VAD accuracy or Android parity.
"""
import hashlib,json,pathlib,tempfile,urllib.request
import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi,hf_hub_download
from v7_source_intake import license_of,digest
REV='446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4'
BASE='https://raw.githubusercontent.com/snakers4/silero-vad/'+REV+'/'
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def get(path,expected,size,work):
    with urllib.request.urlopen(BASE+path,timeout=60) as r:raw=r.read(size+1)
    assert len(raw)==size and hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==expected
    p=pathlib.Path(work)/pathlib.Path(path).name;p.write_bytes(raw)
    return p
def vad(work):
    license=get('LICENSE','0bf5e90cac691b999d4a35044f97167d7bbbf0b9',1075,work)
    assert 'MIT License' in license.read_text()
    p=get('src/silero_vad/data/silero_vad.onnx','f3aa68d990e039c19832edc9c04f79e473bf71b3',2204103,work)
    so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
    session=ort.InferenceSession(str(p),sess_options=so,providers=['CPUExecutionProvider'])
    emit(event='silero_signature',revision=REV,sha256=digest(p),bytes=p.stat().st_size,inputs=[dict(name=x.name,shape=x.shape,type=x.type) for x in session.get_inputs()],outputs=[dict(name=x.name,shape=x.shape,type=x.type) for x in session.get_outputs()])
    assert {x.name for x in session.get_inputs()}=={'input','state','sr'}
    assert {x.name for x in session.get_outputs()}=={'output','stateN'}
    def replay(samples):
        context=np.zeros((1,64),np.float32);state=np.zeros((2,1,128),np.float32);out=[]
        for i in range(0,len(samples),512):
            frame=samples[i:i+512].reshape(1,512)
            x=np.concatenate((context,frame),axis=1)
            probability,state=session.run(['output','stateN'],{'input':x,'state':state,'sr':np.array(16000,dtype=np.int64)})
            assert probability.size==1 and state.shape==(2,1,128) and np.isfinite(state).all()
            v=float(probability.reshape(-1)[0]);assert np.isfinite(v) and 0<=v<=1
            out.append(v);context=x[:,-64:].copy()
        return np.array(out)
    rng=np.random.default_rng(762);t=np.arange(512*64)/16000
    cases={'silence':np.zeros(t.shape,np.float32),'tone':(.2*np.sin(2*np.pi*440*t)).astype(np.float32),'noise':rng.normal(0,.04,t.shape).astype(np.float32),'mixed':np.where(t<1,0,.1*np.sin(2*np.pi*170*t)).astype(np.float32)}
    for name,x in cases.items():
        a,b=replay(x),replay(x)
        assert np.allclose(a,b,rtol=0,atol=1e-7)
        emit(experiment='v7_silero_state_replay',case=name,frames=len(a),minimum=float(a.min()),maximum=float(a.max()),reset_repeat_max_error=float(np.max(np.abs(a-b))),scope='synthetic ABI and state reset only, not VAD accuracy',release_eligible=False)
def tokenizer(work):
    repo='FacebookAI/roberta-base';rev='e2da8e2f811d1448a5b465c236feacd80ffbac7b'
    api=HfApi(token=False);m=api.model_info(repo,revision=rev,files_metadata=True)
    assert license_of(m)=='mit' and not m.private and not m.gated
    specs={s.rfilename:s for s in m.siblings};paths={}
    for n in ('tokenizer.json','vocab.json','merges.txt'):
        s=specs[n];assert 0<s.size<10*1024**2
        p=pathlib.Path(hf_hub_download(repo,n,revision=rev,token=False,cache_dir=work));assert p.stat().st_size==s.size
        raw=p.read_bytes()
        if s.lfs:assert digest(p)==s.lfs.sha256
        else:assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==s.blob_id
        paths[n]=p
    j=json.loads(paths['tokenizer.json'].read_text());v=json.loads(paths['vocab.json'].read_text())
    merges=[tuple(line.split(' ')) for line in paths['merges.txt'].read_text().splitlines() if line.strip() and not line.startswith('#version:')]
    # The pinned legacy serialization omits model.type; the actual BPE
    # vocabulary and merge table must match the separately verified files.
    assert j['model'].get('type','BPE')=='BPE' and j['model']['vocab']==v
    assert j['model'].get('unk_token') in (None,'<unk>')
    assert j['model'].get('dropout') is None
    emit(event='roberta_model_schema',keys=sorted(j['model']),legacy_type_missing='type' not in j['model'])
    assert j['normalizer'] is None and j['pre_tokenizer']['type']=='ByteLevel' and not j['pre_tokenizer']['add_prefix_space'] and j['pre_tokenizer'].get('use_regex',True)
    assert [tuple(x.split(' ') if isinstance(x,str) else x) for x in j['model']['merges']]==merges
    assert len(v) in range(50000,51001) and len(merges) in range(49000,51001) and v['<s>']==0 and v['<pad>']==1 and v['</s>']==2
    from tokenizers import Tokenizer
    import unicodedata
    tok=Tokenizer.from_file(str(paths['tokenizer.json']))
    samples=["I went to school yesterday.","I don't know.","She has two books.","  We   are ready.  ","Can you help me?","I have 123 apples.","a\nb\tc","HELLO, WORLD!","I'm studying English."]
    for s in samples:
        norm=unicodedata.normalize('NFKC',s).casefold().strip()
        ids=tok.encode(norm).ids
        assert 2<=len(ids)<=96 and ids[0]==0 and ids[-1]==2
        emit(event='roberta_ascii_fixture',text=s,ids=ids)
    emit(experiment='v7_roberta_tokenizer_contract',revision=rev,vocab=len(v),merges=len(merges),fixtures=len(samples),scope='upstream tokenizer reference only; Android differential pending',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:vad(w);tokenizer(w)
