"""Research-only test of 1 vs 2 separately captured recordings of isolated words."""
import hashlib
import io
import json
import time
from collections import defaultdict
from pathlib import Path

PAIRS = {
    "three": ("tree", ("θ","r","i")), "tree": ("three", ("t","r","i")),
    "no": ("go", ("n","oʊ")), "go": ("no", ("g","oʊ")),
}
THRESHOLD = 1.5
LIMIT = 18
DATA = "google/speech_commands"
REV = "a751309c0fd613e8a5d30d77900f30e8b42bc2da"
SHARD = "v0.02/validation-00000-of-00001.parquet"
QREPO = "kita0811/eigo-phoneme-lite"
QREV = "64127cf26a0e7a731bd2db09e01eb2dded33a7ab"
QHASH = "f151e16df4b8fa10650c03eb8908a3a0dddc8936171be23adce72f5ef059fb0e"
VREPO = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"
VREV = "bef918530717a49a4c5cf20bc4e364e885cb6a5b"

def summary(rows):
    return dict(pairs=len(rows), single_first=sum(a for a,b in rows),
                single_second=sum(b for a,b in rows), two_take=sum(a and b for a,b in rows),
                contradictory=sum(a!=b for a,b in rows))

def selftest():
    assert summary([(True,False),(True,True),(False,True),(False,False)]) == {
        "pairs":4,"single_first":2,"single_second":2,"two_take":1,"contradictory":2}

def main():
    import numpy as np
    import onnxruntime as ort
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.special import logsumexp
    selftest()
    meta=HfApi().dataset_info(DATA,revision=REV)
    license_id=meta.card_data.license
    assert meta.sha==REV and license_id in ("cc-by-4.0",["cc-by-4.0"])
    def download(repo,rev,name,kind="model"):
        return Path(hf_hub_download(repo,name,revision=rev,repo_type=kind))
    checkpoint=download(QREPO,QREV,"onnx/model_q4.onnx")
    with checkpoint.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==QHASH
    v=json.loads(download(VREPO,VREV,"vocab.json").read_text())
    assert len(v)==42 and v["[PAD]"]==41
    def canon(p):return p.replace("ː","").replace("ɡ","g").replace("ɹ","r")
    ids={canon(p):i for p,i in v.items()}
    blank=41
    sep={v[p] for p in (" ","|") if p in v and v[p]!=blank}
    words={w:tuple(ids[p] for p in seq) for w,(_,seq) in PAIRS.items()}
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    s=ort.InferenceSession(str(checkpoint),sess_options=opts,providers=["CPUExecutionProvider"])
    data=pq.ParquetFile(download(DATA,REV,SHARD,"dataset"))
    by_word=defaultdict(lambda:defaultdict(dict))
    # Parse only the selected label paths, with speaker identity from the original filename.
    for batch in data.iter_batches(columns=["file","audio"],batch_size=128):
        for item in batch.to_pylist():
            path=str(item["file"]).replace("\\","/")
            parts=path.rsplit("/",2)
            if len(parts)<2 or parts[-2] not in PAIRS or "_nohash_" not in parts[-1]:continue
            speaker,take=parts[-1].split("_nohash_",1)
            if not speaker or not take.endswith(".wav"):continue
            raw=item["audio"]["bytes"]
            if not raw:continue
            digest=hashlib.sha256(raw).digest()
            by_word[parts[-2]][speaker].setdefault(digest,raw)
    def fit_score(lp,seq):
        st=np.zeros(2*len(seq)+1,dtype=int);st[::2]=blank;st[1::2]=seq
        skip=np.zeros(len(st),dtype=bool);skip[2:]=(st[2:]!=blank)&(st[2:]!=st[:-2])
        prev=np.full(len(st),-np.inf);prev[0]=0.
        for frame in lp:
            prev=frame[st]+np.logaddexp(np.logaddexp(prev,np.r_[-np.inf,prev[:-1]]),
                np.where(skip,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf))
        return np.logaddexp(prev[-2],prev[-1])
    def infer(raw):
        x,sr=sf.read(io.BytesIO(raw),dtype="float32")
        if sr!=16000 or x.ndim!=1 or not 6000<=len(x)<=24000 or not np.isfinite(x).all():return None
        if float(x.var())<1e-5 or float(np.mean(abs(x)>=.999))>.02:return None
        # Match the fixed 16 kHz setup and preserve unknown output channels.
        x=((x-x.mean())/np.sqrt(x.var()+1e-7))[None,:]
        feed={}
        for channel in s.get_inputs():
            if channel.name=="input_values":feed[channel.name]=x
            elif channel.name=="attention_mask":
                feed[channel.name]=np.ones(x.shape,dtype=np.int32 if channel.type=="tensor(int32)" else np.int64)
            else:raise ValueError("unexpected model input")
        outputs=[z[0] for z in s.run(None,feed) if z.ndim==3 and z.shape[0]==1 and z.shape[2]==44]
        assert len(outputs)==1
        raw=outputs[0].astype(np.float64)
        lp=raw-logsumexp(raw,axis=1,keepdims=True)
        if sep:
            lp[:,blank]=logsumexp(lp[:,[blank,*sorted(sep)]],axis=1);lp[:,list(sep)]=-np.inf
        p=np.argmax(lp,axis=1)
        greedy=tuple(int(j) for i,j in enumerate(p) if j!=blank and (i==0 or p[i-1]!=j))
        return lp,greedy
    def alert(result,w):
        if result is None:return False
        lp,greedy=result;alt=PAIRS[w][0]
        if greedy!=words[alt]:return False
        a,b=fit_score(lp,words[alt]),fit_score(lp,words[w])
        return bool(np.isfinite([a,b]).all() and a-b>=THRESHOLD)
    report={};quality={}
    start=time.perf_counter()
    for spoken in sorted(PAIRS):
        pattern=by_word[spoken]
        eligible=[(sp,a) for sp,a in pattern.items() if len(a)>=2]
        eligible.sort(key=lambda x:hashlib.sha256(("paired-q4-v1:"+x[0]).encode()).digest())
        same=[];contrasts=[];reject=0
        for _,audio in eligible[:LIMIT]:
            pair=[infer(audio[d]) for d in sorted(audio)[:2]]
            reject+=sum(x is None for x in pair)
            same.append(tuple(alert(x,spoken) for x in pair))
            contrasts.append(tuple(alert(x,PAIRS[spoken][0]) for x in pair))
        report[spoken]={"scripted_match":summary(same),"deliberate_prompt_swap_control":summary(contrasts)}
        quality[spoken]={"eligible":len(eligible),"recordings_rejected_quality":reject}
    assert all(report[w]["scripted_match"]["pairs"]>=5 for w in PAIRS), (report,quality)
    print("REAL_RETAKES_Q4_RESULT",json.dumps(dict(dataset=DATA,revision=REV,model_sha=QHASH,
        min_ctc_gain=THRESHOLD,report=report,quality=quality,seconds=round(time.perf_counter()-start,2),
        release_approved=False,limitation="Real independently recorded isolated utterances of the same intended word and speaker. Dataset word labels are not expert phone annotations. Wrong-prompt positives are deliberately mismatched labels, not natural errors. Q4 rule proxy, not Android product parity; no Turkish-L1 or Lena evaluation.")),flush=True)

if __name__=="__main__":
    import sys
    if "--selftest" in sys.argv:selftest();print("RETAKE_SMOKE_OK")
    else:main()
