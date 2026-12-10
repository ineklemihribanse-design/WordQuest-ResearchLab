"""Compare accessible XLSR with HuBERT/WavLM on identical annotated audio.
Koel XLSR-english-01 is gated; no mirror or access bypass. Existing L2
human annotations only, not a new independent minimal-pair recording set.
"""
import argparse,json,gc,tempfile,traceback
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import HfApi,snapshot_download
from sklearn.metrics import average_precision_score
import kaggle_direct_diagnosis_v6 as base
from verifier_thresholds import select_threshold
from learner_boundary_experts import IDX
def emit(tag,**kw):print(tag,json.dumps(kw,allow_nan=False),flush=True)
def score_report(name,s,alt,E,Y,S,parts):
    f,c,d=parts;event=E!=Y;clean=~event;truth=event&(alt==Y);result=[]
    for key,p,r,far,obj in (("strict",.95,.60,.002,"recall"),("recall50",0.,.50,1.,"precision"),("far002",0.,0.,.002,"recall")):
        t=select_threshold(s[c],truth[c],event[c],event[c].astype(int),S[c],p,r,far,objective=obj,wilson_min=.8 if key=="strict" else 0.)
        q=dict(arm=name,policy=key,threshold=t,cal=None if t is None else base.stats(s[c],truth[c],event[c],clean[c],S[c],t),dev=base.stats(s[d],truth[d],event[d],clean[d],S[d],t if t is not None else np.inf),ap=float(average_precision_score(truth[d],np.where(np.isfinite(s[d]),s[d],-1))),release_approved=False)
        emit("DIRECT_RESULT",**q);result.append(q)
    return result
def products(det,alt,E):
    valid=np.isfinite(det)&np.isfinite(alt).all(1)
    q=np.nan_to_num(alt,nan=0.)*np.nan_to_num(det,nan=0.)[:,None]
    q[np.arange(len(E)),E]=0
    return q,valid
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--selftest",action="store_true");p.add_argument("--cap",type=int,default=60);a=p.parse_args()
    base.selftest()
    if a.selftest:return
    assert torch.cuda.device_count()==2 and tuple(map(int,torch.__version__.split("+")[0].split(".")[:2]))>=(2,6)
    torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as w:
        emit("DIRECT_STAGE",stage="collect")
        rows,E,Y,S,parts=base.collect(Path(w),a.cap)
        api=HfApi(token=False)
        pins=[("hubert","facebook/hubert-large-ls960-ft",None),("wavlm","microsoft/wavlm-base-plus","4c66d4806a428f2e922ccfa1a962776e232d487b"),("xlsr","facebook/wav2vec2-xlsr-53-espeak-cv-ft",None)]
        evidence=[];reports=[]
        for j,(name,repo,rev) in enumerate(pins):
            emit("DIRECT_STAGE",stage="download_"+name)
            info=api.model_info(repo,revision=rev,files_metadata=True)
            license=info.card_data.to_dict().get("license") if info.card_data else None
            assert not info.gated and not info.private and (license in ("apache-2.0","mit","cc-by-sa-3.0") or (name=="wavlm" and license is None and rev))
            emit("DIRECT_SOURCE",encoder=repo,revision=info.sha,license=license)
            folder=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
            A,G=base.extract(j%2,name,folder,rows);del G;gc.collect()
            emit("DIRECT_STAGE",stage="fit_"+name)
            det,alt=base.fit_arm(A,E,Y,S,parts,"joint",j%2)
            del A;gc.collect();torch.cuda.empty_cache()
            q,ok=products(det,alt,E);evidence.append((q,ok))
            k=q.argmax(1);score=np.where(ok,q[np.arange(len(E)),k],-np.inf)
            reports.extend(score_report(name,score,k,E,Y,S,parts))
            (a.out/"direct_summary.json").write_text(json.dumps(dict(status="partial",reports=reports,release_approved=False),allow_nan=False))
        stack=np.stack([x[0] for x in evidence]);valid=np.stack([x[1] for x in evidence])
        n=valid.sum(0);mean=stack.sum(0)/np.maximum(n[:,None],1)
        k=mean.argmax(1);s=np.where(n>0,mean[np.arange(len(E)),k],-np.inf)
        reports.extend(score_report("three_encoder_mean",s,k,E,Y,S,parts))
        votes=((stack.argmax(2)==k[None,:])&valid).sum(0)
        agree=np.where(votes>=2,s,-np.inf)
        reports.extend(score_report("two_of_three_agreement",agree,k,E,Y,S,parts))
        # Real annotated phone contrasts, not human-verified word-pair recordings.
        f,c,d=parts
        for names in (("IH","IY"),("TH","T"),("AE","EH")):
            for src,dst in (names,names[::-1]):
                e,y=IDX[src],IDX[dst];cal=c[E[c]==e];dev=d[E[d]==e];event=Y!=E;clean=~event;truth=(Y==y)&(E==e)
                # Directional evaluation penalizes other error types too.
                if not truth[cal].any() or not truth[dev].any():
                    reports.append(dict(arm="human_annotation_contrast",direction=[src,dst],status="insufficient_support",release_approved=False));continue
                q=np.where(n>0,mean[:,y],-np.inf)
                gate,front=base.choose(q[cal],truth[cal],truth[cal],clean[cal],S[cal],goal=.95,far=.002)
                r=dict(arm="human_annotation_contrast",direction=[src,dst],support=dict(cal=int(truth[cal].sum()),dev=int(truth[dev].sum())),threshold=gate[0] if gate else None,dev=base.stats(q[dev],truth[dev],truth[dev],clean[dev],S[dev],gate[0] if gate else np.inf),frontier=base.stats(q[dev],truth[dev],truth[dev],clean[dev],S[dev],front[0]) if front else None,release_approved=False)
                reports.append(r);emit("DIRECT_RESULT",**r)
        (a.out/"direct_summary.json").write_text(json.dumps(dict(status="completed",reports=reports,release_approved=False),allow_nan=False))
if __name__=="__main__":
    try:main()
    except Exception as e:
        emit("DIRECT_SAFE_ERROR",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(e.__traceback__)[-5:]])
        raise SystemExit(1)
