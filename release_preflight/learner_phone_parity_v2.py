"""Speaker-balanced actual learner PCM lifecycle parity.
Pinned SpeechOcean762 test cohort already used in research, not independent
acceptance. No audio, transcripts, speaker identifiers or weights exported."""
import argparse,hashlib,io,json,re,subprocess,sys,time,gc
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi,hf_hub_download
from real_mobile_pack_v1 import ROOT,verify,sha
from paired_phone_lifecycle_v1 import session,hasharray,ATOL,RTOL
REPO="mispeech/speechocean762"
REV="06385584fad212b26134c656fdd3ccf9f093f33e"
def run(contract):
    sys.path.insert(0,str(contract))
    from joint_phone_parity_v1 import compare
    subprocess.run([sys.executable,"-u",str(ROOT/"android-lab/prepare_model.py")],cwd=ROOT,check=True)
    root=ROOT/"android-lab/app/src/main/assets/baseline";d=verify(root,"baseline")
    assert d["sha256"]=="87d0debefeef6ebbc2b5e5bcdafeeebf171714c424abe517c66cedac198eba06" and d["blank"]==40
    api=HfApi(token=False);info=api.dataset_info(REPO,revision=REV,files_metadata=True)
    assert info.sha==REV and info.card_data.to_dict().get("license")=="cc-by-4.0" and not info.private and not info.gated
    shards=sorted([s for s in info.siblings if re.fullmatch(r"data/test-.*[.]parquet",s.rfilename)],key=lambda s:s.rfilename)
    assert shards
    samples=[];seen=set();rejected=0
    for shard in shards:
        p=Path(hf_hub_download(REPO,shard.rfilename,repo_type="dataset",revision=REV,token=False))
        assert p.stat().st_size==shard.size
        if shard.lfs:assert sha(p)==shard.lfs.sha256
        for batch in pq.ParquetFile(p).iter_batches(columns=["speaker","audio"],batch_size=8):
            for row in batch.to_pylist():
                sp=str(row["speaker"])
                if sp in seen:continue
                try:x,sr=sf.read(io.BytesIO(row["audio"]["bytes"]),dtype="float32")
                except Exception:rejected+=1;continue
                if sr!=16000 or x.ndim!=1 or not 3200<=len(x)<=160000 or not np.isfinite(x).all() or x.std()<1e-4:
                    rejected+=1;continue
                seen.add(sp);x=np.clip(x,-1,32767/32768);x=np.rint(x*32768).astype("<i2").astype("f")/32768
                x=np.ascontiguousarray(((x-x.mean())/max(float(x.std()),1e-7)).reshape(1,-1))
                samples.append(x)
                if len(samples)>=24:break
            if len(samples)>=24:break
        if len(samples)>=24:break
    assert len(samples)==24
    model=root/"model.onnx";resident=session(model,2);single=session(model,1)
    def infer(s,x):
        t=time.perf_counter();y=s.run([d["output"]],{d["input"]:x})[0]
        if d["layout"]=="BCT":y=y.transpose(0,2,1)
        return np.ascontiguousarray(y),(time.perf_counter()-t)*1000
    rows=[]
    for i,x in enumerate(samples):
        a,ms=infer(resident,x)
        for mode in ("warm2","reload2","warm1"):
            s=resident if mode=="warm2" else single if mode=="warm1" else session(model,2)
            b,elapsed=infer(s,x)
            r=compare(a,b,blank_id=d["blank"],atol=ATOL,rtol=RTOL)
            rows.append(dict(mode=mode,exact=hasharray(a)==hasharray(b),inference_ms=elapsed,**r))
            del s,b
            if mode=="reload2":gc.collect()
    for mode in ("warm2","reload2","warm1"):
        rs=[r for r in rows if r["mode"]==mode]
        print("LEARNER_PARITY",json.dumps(dict(mode=mode,records=len(rs),exact=sum(r["exact"] for r in rs),within_tolerance=sum(r["numeric_within_tolerance"] for r in rs),ctc_equal=sum(r["ctc_equal"] for r in rs),frame_mismatches=sum(r["frame_mismatches"] for r in rs),research_parity=sum(r["research_parity"] for r in rs),max_abs=max(r["max_abs"] for r in rs),p95_ms=float(np.percentile([r["inference_ms"] for r in rs],95)),release_eligible=False),allow_nan=False),flush=True)
    print("LEARNER_PARITY_TERMINAL",json.dumps(dict(dataset=REPO,revision=REV,license="CC BY 4.0 declared",speakers=len(seen),records=len(samples),comparisons=len(rows),rejected=rejected,scope="first eligible record per speaker, previously reused development cohort; no correctness or independent diagnosis acceptance",release_eligible=False)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--contract",type=Path,required=True);run(p.parse_args().contract)
