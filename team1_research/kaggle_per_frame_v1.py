"""PER-MDD paper-inspired frame-level retrieval, free sequence decoding.
Paper arXiv:2511.20107; exact author reproduction not claimed.
Same local fit/cal/dev split, 500 fit utterances, human phone centers in bank.
No expected prompt or human boundaries at inference. Research only.
"""
import argparse,collections,json,tempfile,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel
from huggingface_hub import HfApi,snapshot_download
import sequence_multitask_ctc as base

MODELS={"paper_hubert_large":"facebook/hubert-large-ls960-ft","wavlm":"microsoft/wavlm-base-plus"}
FIXED_WAVLM="4c66d4806a428f2e922ccfa1a962776e232d487b"
def emit(tag,**data):print(tag,json.dumps(data,allow_nan=False),flush=True)
def get_model(key):
    repo=MODELS[key];info=HfApi(token=False).model_info(repo,revision=FIXED_WAVLM if key=="wavlm" else None)
    assert info.sha and info.card_data
    license=info.card_data.to_dict().get("license")
    if key=="wavlm" and license is None:license="cc-by-sa-3.0"
    assert license in ("apache-2.0","mit","cc-by-sa-3.0")
    folder=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
    emit("PER_SOURCE",model=key,revision=info.sha,license=license)
    return folder
def frames(net,rows,device):
    st,rf=1,1
    for k,s in zip(net.config.conv_kernel,net.config.conv_stride):
        rf+=(k-1)*st;st*=s
    with torch.inference_mode():
        for i in range(0,len(rows),4):
            rr=rows[i:i+4];x,mask,l=base.batch(rr)
            with torch.autocast("cuda",dtype=torch.float16):
                o=net(x.to(device),attention_mask=mask.to(device)).last_hidden_state
            for j,r in enumerate(rr):
                n=(int(l[j])-rf)//st+1
                yield r,o[j,:n].float(),(np.arange(n)*st+(rf-1)/2)/16000
def build(net,rows,device):
    P={k:[] for k in ("mid","mean","all")};Y={k:[] for k in P}
    for r,h,t in frames(net,rows,device):
        for lo,hi,y in r[8]:
            ids=np.flatnonzero((t>=lo)&(t<hi))
            if not len(ids):ids=np.array([np.argmin(abs(t-(lo+hi)/2))])
            z=h[torch.tensor(ids,device=device)]
            for key,rep in (("mid",z[len(z)//2:len(z)//2+1]),("mean",z.mean(0,keepdim=True)),("all",z)):
                P[key].append(rep.half().cpu());Y[key].extend([y+1]*len(rep))
    out={}
    for k in P:
        # No artificial blank labels; threshold rejection serves as blank.
        v=F.normalize(torch.cat(P[k]).to(device).float(),dim=1).half()
        out[k]=(v,torch.tensor(Y[k],device=device,dtype=torch.long))
    return out
def decode(values,labels,k,threshold):
    # global top-k cosine, majority vote with deterministic tie break
    votes=torch.zeros((len(values),40),device=values.device,dtype=torch.int32)
    votes.scatter_add_(1,labels[:,:k],(values[:,:k]>=threshold).int())
    lab=votes.argmax(1).tolist()
    return [x for j,x in enumerate(lab) if x and (j==0 or lab[j-1]!=x)]
def retrieve(h,bank):
    v,y=bank;out=[];labs=[]
    q=F.normalize(h,dim=1).half()
    for u in q.split(128):
        vals,ix=(u@v.T).topk(10,dim=1)
        out.append(vals.float());labs.append(y[ix])
    return torch.cat(out),torch.cat(labs)
def update(c,r,hyp):
    ref,obs,_,truth,gold_gaps=r[3:8]
    c["per_errors"]+=int(base.dp(obs,hyp)[-1,-1]);c["observed"]+=len(obs)
    pred,gaps,_=base.consensus(ref,hyp)
    for e,y,p in zip(ref,truth,pred):
        for kind,t,a in (("sub",y not in (0,e),p not in (None,0,e)),("del",y==0,p==0)):
            c[kind+"_events"]+=t;c[kind+"_negative"]+=not t
            hit=t and a and p==y
            c[kind+"_tp"]+=hit;c[kind+"_fp"]+=a and not hit
            c[kind+"_false_alarm"]+=a and not t
    for t,p in zip(gold_gaps,gaps):
        if len(t)>1:continue
        v=bool(t);a=p is not None and len(p)>0;hit=v and a and tuple(t)==p
        c["ins_events"]+=v;c["ins_negative"]+=not v;c["ins_tp"]+=hit;c["ins_fp"]+=a and not hit;c["ins_false_alarm"]+=a and not v
def report(c):
    out={};fs=[]
    for k in ("sub","del","ins"):
        n,t,f,a=c[k+"_events"],c[k+"_tp"],c[k+"_fp"],c[k+"_false_alarm"]
        out[k]={"events":n,"tp":t,"fp":f,"precision":t/(t+f) if t+f else None,"recall":t/n if n else None,"negative_far":a/max(1,c[k+"_negative"])}
        if n:fs.append(2*t/max(1,n+t+f))
    return {"observed_phone_error_rate":c["per_errors"]/max(1,c["observed"]),"events":out,"exact_macro_f1":float(np.mean(fs))}
def run(gpu,key,folder,parts,out):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=f"cuda:{gpu}"
    net=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=Path(folder,"model.safetensors").exists(),weights_only=True).to(device).eval()
    fit=sorted(parts["fit"],key=lambda r:r[0])[:500]
    pool=build(net,fit,device);emit("PER_BANK",model=key,fit_clips=len(fit),fit_speakers=len({r[1] for r in fit}),sizes={k:len(v[0]) for k,v in pool.items()})
    params=[(p,k,t) for p in pool for k in (5,10) for t in (.6,.7,.8)]
    def evaluate(rows,arms):
        cnt={p:collections.Counter() for p in arms}
        for i,(r,h,t) in enumerate(frames(net,rows,device)):
            for p in set(q[0] for q in arms):
                vals,lab=retrieve(h,pool[p])
                for q in arms:
                    if q[0]==p:update(cnt[q],r,decode(vals,lab,q[1],q[2]))
            if i%100==0:emit("PER_PROGRESS",model=key,clips=i,total=len(rows))
        return {p:report(c) for p,c in cnt.items()}
    cal=evaluate(parts["cal"],params)
    chosen=max(params,key=lambda p:(cal[p]["exact_macro_f1"],-cal[p]["observed_phone_error_rate"]))
    # Fixed paper-style baseline (mid/10/.7) alongside calibration-selected variant.
    fixed=("mid",10,.7);arms=list(dict.fromkeys([chosen,fixed]));dev=evaluate(parts["dev"],arms)
    result={"model":key,"status":"completed","fit_clips":len(fit),"cal_clips":len(parts["cal"]),"dev_clips":len(parts["dev"]),
        "selected":list(chosen),"calibration":[{"params":list(p),**m} for p,m in cal.items()],
        "development":[{"params":list(p),**m} for p,m in dev.items()],
        "scope":"fully annotated known subset; fit pool excludes insertions from base auxiliary centers; no prompt at inference; reused development speakers","release_approved":False}
    (Path(out)/f"per_{key}.json").write_text(json.dumps(result,allow_nan=False));emit("PER_DONE",model=key,selected=list(chosen))
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--cap",type=int,default=150);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);assert torch.cuda.device_count()==2;torch.set_num_threads(2);base.selftest()
    with tempfile.TemporaryDirectory(prefix="per-mdd-") as tmp:
        parts=base.collect(Path(tmp),a.cap)
        folders={k:get_model(k) for k in MODELS};ctx=mp.get_context("spawn")
        jobs=[ctx.Process(target=run,args=(i,k,folders[k],parts,str(a.out))) for i,k in enumerate(MODELS)]
        for j in jobs:j.start()
        for j in jobs:j.join()
        reports=[]
        for k,j in zip(MODELS,jobs):
            f=a.out/f"per_{k}.json";reports.append(json.loads(f.read_text()) if j.exitcode==0 and f.exists() else {"model":k,"status":"failed","exit":j.exitcode})
        (a.out/"per_summary.json").write_text(json.dumps({"reports":reports,"release_approved":False},allow_nan=False));assert any(r["status"]=="completed" for r in reports)
if __name__=="__main__":main()
