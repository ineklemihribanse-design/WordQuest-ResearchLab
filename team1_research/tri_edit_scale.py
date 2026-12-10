"""Dual-GPU scaled acoustic adaptation. Private research, aggregate only.
L2-ARCTIC fully annotated cap120/speaker; original EpaDB TRAIN only.
No restricted source tokens, checkpoints, or row-level exports.
"""
import argparse,collections,gc,hashlib,json,math,multiprocessing as mp,re,subprocess,tempfile,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score
from huggingface_hub import HfApi,snapshot_download
import parselmouth
from parselmouth.praat import call
import acoustic_evolution_v1 as evo
from learner_boundary_experts import IDX
from full_l2_target_experts import sha_file
from verifier_thresholds import select_threshold
EPA="c697e2994d227e8fd7d48bc014e12777a0292424"
def emit(tag,**kw):print(tag,json.dumps(kw,allow_nan=False),flush=True)
def epa_bank(root,excluded,cap=48):
    root.mkdir();subprocess.run(["git","init","-q",str(root)],check=True)
    def git(*a,**kw):return subprocess.run(["git","-C",str(root),*a],check=True,**kw)
    git("remote","add","origin","https://github.com/donggangj/EpaDB.git")
    git("fetch","--depth=1","origin",EPA,timeout=900)
    assert subprocess.check_output(["git","-C",str(root),"rev-parse","FETCH_HEAD"],text=True).strip()==EPA
    git("checkout","--detach","FETCH_HEAD",stdout=subprocess.DEVNULL)
    count=collections.Counter();audit=collections.Counter();out=[];seen=set(excluded)
    files=sorted((root/"train").rglob("*"),key=lambda p:hashlib.sha256(str(p.relative_to(root)).encode()).digest())
    for p in files:
        if p.suffix.lower()!=".textgrid" or p.parent.name.lower()!="annotations_1":continue
        sp=p.parent.parent
        if count[sp.name]>=cap:continue
        w=next((q for q in (sp/"waveforms").glob(p.stem+".*") if q.suffix.lower()==".wav"),None)
        if w is None:audit["missing_audio"]+=1;continue
        h=sha_file(w)
        if h in seen:audit["duplicate"]+=1;continue
        try:
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
            x=x.astype("f")/32768.
            if sr!=16000:
                g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g).astype("f")
            dur=len(x)/16000
            if not .5<=dur<=9 or not np.isfinite(x).all() or x.std()<1e-5:continue
            tg=parselmouth.Data.read(str(p))
            tier=next(i for i in range(1,call(tg,"Get number of tiers")+1) if call(tg,"Get tier name",i).strip().lower()=="annotation")
            spans=[]
            for j in range(1,call(tg,"Get number of intervals",tier)+1):
                label=re.sub(r"[012]$","",call(tg,"Get label of interval",tier,j).strip())
                if label not in IDX:audit["unknown"]+=1;continue
                lo=call(tg,"Get start time of interval",tier,j);hi=call(tg,"Get end time of interval",tier,j)
                if 0<=lo<hi<=dur+.0001 and hi-lo>=.02:spans.append((lo,min(hi,dur),IDX[label]))
            if len(spans)<5:continue
            seen.add(h);count[sp.name]+=1;out.append(((x-x.mean())/max(x.std(),1e-5),spans))
        except (ValueError,RuntimeError,StopIteration,IndexError) as e:audit[type(e).__name__]+=1
    assert len(count)>=10 and len(out)>=200
    emit("DIRECT_SUPPORT",source="EpaDB original train only",revision=EPA,clips=len(out),speakers=len(count),positions=sum(len(s) for x,s in out),audit=dict(audit))
    return out
def warm_loss(net,r,dev):
    x,spans=r;z,_=net(torch.from_numpy(x).to(dev))
    t=(torch.arange(len(z),device=dev)*net.stride+(net.rf-1)/2)/16000
    v=[];y=[]
    for lo,hi,k in spans:
        mask=(t>=lo)&(t<hi)
        if mask.any():v.append(z[mask].mean(0));y.append(k)
    if not v:return None
    h=torch.stack(v);y=torch.tensor(y,device=dev)
    return F.cross_entropy(net.phone(h),y)+.25*F.binary_cross_entropy_with_logits(net.attr(h),evo.base.ATTR.to(dev)[y])
def joint_loss(net,r,dev,hard):
    z,o=net(torch.from_numpy(r[2]).to(dev));p,d,a,_,e,y=net.slot(z,r)
    err=e!=y;target=evo.base.ATTR.to(dev)[y]
    L=evo.ctc(o,r[4])+.7*F.cross_entropy(p,y)+.25*F.binary_cross_entropy_with_logits(a,target)
    L=L+.5*(F.binary_cross_entropy_with_logits(d,err.float(),reduction="none")*torch.where(err,3.,1.)).mean()
    # Manual-span consistency only during fitting; held inputs automatic.
    pg,_,_,_,_,_=net.slot(z,r,gold=True)
    L=L+.2*F.cross_entropy(pg,y)+.1*F.kl_div(p.log_softmax(1),pg.detach().softmax(1),reduction="batchmean")
    if hard:
        wrong=p.masked_fill(F.one_hot(e,39).bool(),-1e4)
        score=wrong.max(1).values-p.gather(1,e[:,None]).flatten()+d
        if (~err).any():
            clean=score[~err];q=clean.topk(max(1,math.ceil(.05*len(clean)))).values
            L=L+.3*F.softplus(q).mean()
            if err.any():L=L+.25*F.softplus(q[None,:]-score[err][:,None]+.4).mean()
        if err.any():
            good=p.gather(1,y[:,None]).flatten();other=p.masked_fill(F.one_hot(y,39).bool(),-1e4).max(1).values
            L=L+.2*F.softplus(other[err]-good[err]+.3).mean()
    return L
def cal_key(v):
    e=v["E"]!=v["Y"];truth=e&(v["alt"]==v["Y"])
    t=select_threshold(v["score"],truth,e,e.astype(int),v["S"],0.,0.,.002)
    n=int((truth&(v["score"]>=t)).sum()) if t is not None else 0
    return (n/max(1,int(e.sum())),float(average_precision_score(truth,v["score"])))
def worker(gpu,name,folder,parts,external,deadline,out):
    path=Path(out)/("arm_"+name+".json");start=time.monotonic()
    rec=dict(arm=name,status="running",epochs=[],release_approved=False)
    try:
        torch.set_num_threads(2);torch.cuda.set_device(gpu);torch.manual_seed(762);rng=np.random.default_rng(762)
        dev=f"cuda:{gpu}";net=evo.Net(folder,4,False).to(dev);net.enc.eval()
        enc=[p for p in net.enc.parameters() if p.requires_grad];head=[p for k,p in net.named_parameters() if not k.startswith("enc.")]
        opt=torch.optim.AdamW([dict(params=enc,lr=2e-5),dict(params=head,lr=4e-4)],weight_decay=.02)
        rec["trainable_encoder"]=sum(p.numel() for p in enc);assert rec["trainable_encoder"]>0
        initial=enc[-1].detach().cpu().clone();torch.cuda.reset_peak_memory_stats(gpu)
        speakers=sorted({r[1] for r in parts["fit"]},key=lambda s:hashlib.sha256(("edit-hold:"+s).encode()).digest())
        reserved=set(speakers[:4]);fit=[r for r in parts["fit"] if r[1] not in reserved]
        verifier=[r for r in parts["fit"] if r[1] in reserved]
        assert len({r[1] for r in fit})==8 and len({r[1] for r in verifier})==4
        best=None;state=None;stale=0
        # One EpaDB identity warm-up, then up to four L2 epochs. Gradient
        # accumulation without padded FP16 kernels that failed previously.
        for ep in range(5):
            if time.monotonic()>deadline-180:break
            net.train();net.enc.eval();data=external if ep==0 else fit
            order=rng.permutation(len(data));losses=[];updates=0;interrupted=False
            opt.zero_grad(set_to_none=True)
            for st in range(0,len(order),4):
                if time.monotonic()>deadline-180:interrupted=True;break
                ix=order[st:st+4];used=0
                for j in ix:
                    loss=warm_loss(net,data[j],dev) if ep==0 else joint_loss(net,data[j],dev,ep>=2)
                    if loss is None:continue
                    assert torch.isfinite(loss)
                    (loss/len(ix)).backward();used+=1;losses.append(float(loss.detach()))
                if used:
                    torch.nn.utils.clip_grad_norm_(enc+head,2.);opt.step();updates+=1
                opt.zero_grad(set_to_none=True)
                if st%200==0:emit("DIRECT_EPOCH",arm=name,epoch=ep,seen=st,total=len(data),gpu=gpu)
            if interrupted:break
            assert updates>0 and not torch.equal(initial,enc[-1].detach().cpu()),"no encoder updates"
            row=dict(epoch=ep,source="EpaDB_train" if ep==0 else "L2_fit",clips=len(data),updates=updates,loss=float(np.mean(losses)))
            if ep>0:
                c=evo.evaluate(net,parts["cal"],dev);key=(-c["seq"]["observed_phone_error_rate"],c["seq"]["exact_macro_f1"]);row["cal_per"]=-key[0];row["cal_macro_f1"]=key[1]
                if best is None or key>best:
                    best=key;state={k:p.detach().cpu().clone() for k,p in net.named_parameters() if p.requires_grad};rec["selected_epoch"]=ep;stale=0
                else:stale+=1
            rec["epochs"].append(row);evo.atomic(path,rec);emit("DIRECT_EPOCH",arm=name,**row)
            if stale>=2:break
        if state is None:raise TimeoutError("no completed L2 epoch")
        with torch.no_grad():
            for k,p in net.named_parameters():
                if k in state:p.copy_(state[k].to(dev))
        c=evo.evaluate(net,parts["cal"],dev);d=evo.evaluate(net,parts["dev"],dev)
        rec.update(status="acoustic_completed",cal_seq=c["seq"],dev_seq=d["seq"],policies=evo.decision(c,d),peak_vram_mib=float(torch.cuda.max_memory_allocated(gpu)/2**20),seconds=time.monotonic()-start)
        evo.atomic(path,rec)
        from tri_edit_engine import run
        def bounded(rows):
            by=collections.defaultdict(list)
            for r in rows:by[r[1]].append(r)
            return [r for sp,v in sorted(by.items()) for r in v[:48]]
        rec["tri_edit"]=run(net,{"verifier":bounded(verifier),"cal":bounded(parts["cal"]),"dev":bounded(parts["dev"])},dev,deadline-900,name,out)
        rec["status"]="completed"
    except Exception as e:
        rec.update(status="failed",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(e.__traceback__)[-4:]])
    evo.atomic(path,rec);emit("DIRECT_RESULT",**rec)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--selftest",action="store_true");p.add_argument("--cap",type=int,default=120);a=p.parse_args()
    evo.selftest()
    from tri_edit_engine import selftest
    selftest()
    if a.selftest:return
    assert torch.cuda.device_count()==2 and a.cap==120 and tuple(map(int,torch.__version__.split("+")[0].split(".")[:2]))>=(2,6)
    torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+260*60
    with tempfile.TemporaryDirectory(prefix="tri-edit-") as w:
        root=Path(w);l=root/"l2";l.mkdir()
        emit("DIRECT_STAGE",stage="L2_scale");parts=evo.collect(l,a.cap)
        assert len(parts["fit"])>=600
        emit("DIRECT_STAGE",stage="EpaDB_train");external=epa_bank(root/"epa",{r[0] for rows in parts.values() for r in rows})
        api=HfApi(token=False);folders={}
        for name,repo,rev in [("xlsr","facebook/wav2vec2-xlsr-53-espeak-cv-ft","2c733782da5604684829819a5eb744c193fe9398"),("hubert","facebook/hubert-base-ls960",None)]:
            info=api.model_info(repo,revision=rev,files_metadata=True)
            license=info.card_data.to_dict().get("license") if info.card_data else None
            assert not info.private and not info.gated and license in ("apache-2.0","mit")
            emit("DIRECT_SOURCE",encoder=repo,revision=info.sha,license=license)
            folders[name]=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
        emit("DIRECT_STAGE",stage="concurrent_two_gpu_training")
        ctx=mp.get_context("spawn");jobs=[ctx.Process(target=worker,args=(i,name,folders[name],parts,external,deadline,str(root))) for i,name in enumerate(folders)]
        for job in jobs:job.start()
        for job in jobs:job.join(max(0,deadline+60-time.monotonic()))
        for job in jobs:
            if job.is_alive():job.terminate();job.join()
        reports=[]
        for name,job in zip(folders,jobs):
            f=root/("arm_"+name+".json")
            rec=json.loads(f.read_text()) if f.exists() else dict(arm=name,status="failed",exit_code=job.exitcode,release_approved=False)
            if rec["status"]=="running":rec["status"]="interrupted_budget"
            reports.append(rec)
        completed=sum(r["status"]=="completed" for r in reports)
        if completed==2:
            from tri_edit_engine import transfer
            reports.append(dict(arm="cross_encoder_transfer",status="completed",comparisons=transfer(root),release_approved=False))
        evo.atomic(a.out/"direct_summary.json",dict(status="completed" if completed else "failed",reports=reports,release_approved=False))
        assert completed,"no completed arms"
if __name__=="__main__":
    try:main()
    except Exception as e:
        emit("DIRECT_SAFE_ERROR",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(e.__traceback__)[-5:]])
        raise SystemExit(1)
