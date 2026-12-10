"""DNSMOS P.835 + ASR-linked quality calibration, public LibriSpeech train only.
Source model from Microsoft DNS-Challenge (CC BY 4.0 content, MIT code).
Simulated corruption is not human MOS or real-device validation.
"""
import hashlib,io,json,pathlib,tempfile,urllib.request,collections,time
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from v7_source_intake import checked,license_of
from stream_scale import partition
from duplex_pipeline import zipformer
from voice_real_pilot import tokens,distance
REV='785ab12275d5cf9341c5e946b0eee9f8825ece3b'
BASE='https://raw.githubusercontent.com/microsoft/DNS-Challenge/'+REV+'/'
def emit(**x):print(json.dumps(x,allow_nan=False),flush=True)
def fetch(name,sha,size):
    with urllib.request.urlopen(BASE+name,timeout=60) as r:b=r.read(size+1)
    assert len(b)==size and hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==sha
    return b
def run(work):
    import onnxruntime as ort,soundfile as sf
    from scipy.signal import lfilter
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import confusion_matrix,roc_auc_score
    lic=fetch('LICENSE','085c3ca0c4920beedbf179f7987e705aec84115b',19047).decode()
    assert 'Creative Commons' in lic and 'Attribution 4.0' in lic
    raw=fetch('DNSMOS/DNSMOS/sig_bak_ovr.onnx','814b8dc6dafa729c0b821a64bef2e7156dc0c01a',1157965)
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    sess=ort.InferenceSession(raw,sess_options=options,providers=['CPUExecutionProvider'])
    assert len(sess.get_inputs())==1
    inp=sess.get_inputs()[0].name
    emit(event='dnsmos_model',revision=REV,sha256=hashlib.sha256(raw).hexdigest(),scope='Microsoft DNS Challenge SIG BAK OVRL P.835')
    def mos(x):
        # Repeat shorter clips as in upstream, 9.01s windows at 1s stride.
        w=144160
        z=np.tile(x,max(1,int(np.ceil(w/len(x)))))
        scores=[]
        for start in range(0,len(z)-w+1,16000):
            y=np.asarray(sess.run(None,{inp:z[start:start+w][None,:].astype('float32')})[0]).reshape(-1)
            assert len(y)==3 and np.isfinite(y).all()
            scores.append([np.polyval(p,v) for p,v in zip(([-.08397278,1.22083953,.0052439],[-.13166888,1.60915514,-.39604546],[-.06766283,1.11546468,.04602535]),y)])
        return np.mean(scores,0)
    api=HfApi(token=False);repo='openslr/librispeech_asr';rev='71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
    m=api.dataset_info(repo,revision=rev,files_metadata=True);assert license_of(m)=='cc-by-4.0' and not m.gated and not m.private
    shards=sorted([s for s in m.siblings if s.rfilename.startswith('clean/train.100/') and s.rfilename.endswith('.parquet') and s.lfs and isinstance(s.size,int) and 0<s.size<=512*1024**2],key=lambda s:s.rfilename)
    assert shards
    rows={k:[] for k in ('fit','cal','dev')};seen=set();sp=collections.Counter();speakers={k:set() for k in rows}
    for s in shards[:6]:
        p=checked(repo,rev,s,work)
        for b in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['audio','speaker_id','text']):
            for r in b.to_pylist():
                sid=str(r['speaker_id']);part=partition(sid);h=hashlib.sha256(r['audio']['bytes']).hexdigest()
                if part not in rows or len(rows[part])>=160 or sp[sid]>=24 or h in seen:continue
                x,sr=sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32');ref=tokens(r['text'])
                if sr!=16000 or x.ndim!=1 or not 2<=len(x)/sr<=15 or not np.isfinite(x).all() or not ref or np.std(x)<1e-4:continue
                rows[part].append((x,ref));sp[sid]+=1;seen.add(h);speakers[part].add(sid)
        if all(len(v)>=160 for v in rows.values()):break
    assert all(len(v)>=60 for v in rows.values()) and all(len(v)>=3 for v in speakers.values())
    assert not any(speakers[a]&speakers[b] for a,b in (('fit','cal'),('fit','dev'),('cal','dev')))
    emit(event='quality_cohort',records={k:len(v) for k,v in rows.items()},speakers={k:len(v) for k,v in speakers.items()},revision=rev)
    asr=zipformer(work)
    def decode(x):
        s=asr.create_stream()
        for i in range(0,len(x),1280):
            s.accept_waveform(16000,x[i:i+1280])
            while asr.is_ready(s):asr.decode_stream(s)
        s.accept_waveform(16000,np.zeros(4800,dtype='float32'));s.input_finished()
        while asr.is_ready(s):asr.decode_stream(s)
        return tokens(asr.get_result(s))
    data={k:[] for k in rows};stats=collections.defaultdict(list)
    for part,items in rows.items():
        for i,(x,ref) in enumerate(items):
            rng=np.random.default_rng(762+i)
            noise=rng.normal(size=len(x)).astype('float32');noise*=np.std(x)/max(np.std(noise),1e-8)
            impulse=np.zeros(2401,dtype='float32');impulse[0]=1;impulse[960]=.45;impulse[2400]=.22
            variants={'original':x,'noise10':np.clip(x+noise*.316,-1,1),'noise0':np.clip(x+noise,-1,1),'clipping':np.clip(x*5,-1,1),'echo':np.clip(lfilter(impulse,[1.],x),-1,1).astype('float32')}
            for kind,z in variants.items():
                t=time.perf_counter();m=mos(z);ms=(time.perf_counter()-t)*1000
                hyp=decode(z);wer=distance(ref,hyp)/len(ref)
                features=np.r_[m,np.mean(np.abs(z)>=.999),np.log10(np.sqrt(np.mean(z*z))+1e-6),np.mean(np.abs(z)<.005)]
                data[part].append((features,int(wer>.15),kind,wer))
                if part=='dev':stats[kind].append((m,wer,ms))
        emit(event='quality_split_done',split=part,variants=len(data[part]))
    def pack(k):return np.stack([v[0] for v in data[k]]),np.array([v[1] for v in data[k]])
    fx,fy=pack('fit');cx,cy=pack('cal');dx,dy=pack('dev')
    assert len(set(fy))==len(set(cy))==len(set(dy))==2
    for name,cols in [('technical_only',slice(3,None)),('mos_only',slice(0,3)),('combined',slice(None))]:
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,class_weight='balanced',random_state=762))
        model.fit(fx[:,cols],fy);cp=model.predict_proba(cx[:,cols])[:,1];dp=model.predict_proba(dx[:,cols])[:,1]
        def score(y,p,t):
            tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
            return dict(risk_recall=tp/max(1,tp+fn),false_warning=fp/max(1,fp+tn),precision=tp/max(1,tp+fp),confusion=[[tn,fp],[fn,tp]])
        opts=[(float(t),score(cy,cp,t)) for t in np.arange(.1,1,.025)]
        ok=[(t,r) for t,r in opts if r['risk_recall']>=.85 and r['false_warning']<=.15]
        t,cr=min(ok,key=lambda v:v[1]['false_warning']) if ok else (1.01,score(cy,cp,1.01))
        dr=score(dy,dp,t)
        emit(experiment='v7_audioquality_'+name,threshold=t,cal=cr,dev=dr,dev_auc=float(roc_auc_score(dy,dp)),quality_gate_pass=bool(ok and dr['risk_recall']>=.85 and dr['false_warning']<=.15),scope='synthetic corruption and read-reference ASR risk; no human MOS or real echo acceptance',release_eligible=False)
    for k,v in stats.items():
        emit(event='quality_degradation',condition=k,records=len(v),mean_mos=np.mean([r[0] for r in v],0).tolist(),mean_clip_wer=float(np.mean([r[1] for r in v])),p95_ms=float(np.percentile([r[2] for r in v],95)))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
