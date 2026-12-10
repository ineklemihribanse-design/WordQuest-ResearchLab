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
            pcmhash=hashlib.sha256(np.round(np.clip(x,-1,1)*32767).astype("<i2").tobytes()).hexdigest()
            if pcmhash in excluded:audit["pcm_overlap"]+=1;continue
            seen.add(h);count[sp.name]+=1;out.append(((x-x.mean())/max(x.std(),1e-5),spans,sp.name))
        except (ValueError,RuntimeError,StopIteration,IndexError) as e:audit[type(e).__name__]+=1
    assert len(count)>=10 and len(out)>=200
    emit("DIRECT_SUPPORT",source="EpaDB original train only",revision=EPA,clips=len(out),speakers=len(count),positions=sum(len(s) for x,s,sp in out),audit=dict(audit))
    return out
def warm_loss(net,r,dev):
    x,spans,_=r;z,_=net(torch.from_numpy(x).to(dev))
    t=(torch.arange(len(z),device=dev)*net.stride+(net.rf-1)/2)/16000
    v=[];y=[]
    for lo,hi,k in spans:
        mask=(t>=lo)&(t<hi)
        if mask.any():v.append(z[mask].mean(0));y.append(k)
    if not v:return None
    h=torch.stack(v);y=torch.tensor(y,device=dev)
    return F.cross_entropy(net.phone(h),y)+.25*F.binary_cross_entropy_with_logits(net.attr(h),evo.base.ATTR.to(dev)[y])

def validate(net,rows,dev):
    net.eval();hit=np.zeros(39,np.int64);n=np.zeros(39,np.int64)
    with torch.inference_mode():
        for x,spans,_ in rows:
            z,_=net(torch.from_numpy(x).to(dev))
            t=(torch.arange(len(z),device=dev)*net.stride+(net.rf-1)/2)/16000
            v=[];y=[]
            for lo,hi,k in spans:
                m=(t>=lo)&(t<hi)
                if m.any():v.append(z[m].mean(0));y.append(k)
            if not v:continue
            p=net.phone(torch.stack(v)).argmax(1).cpu().numpy();y=np.asarray(y)
            n+=np.bincount(y,minlength=39);hit+=np.bincount(y[p==y],minlength=39)
    assert n.sum()>100
    return (float((hit[n>0]/n[n>0]).mean()),float(hit.sum()/n.sum()))
def adapt_worker(gpu,name,folder,fit,cal,out):
    path=Path(out)/name
    try:
        torch.set_num_threads(2);torch.cuda.set_device(gpu);torch.manual_seed(762);rng=np.random.default_rng(762)
        dev=f"cuda:{gpu}";net=evo.Net(folder,4,False).to(dev);net.enc.eval()
        opt=torch.optim.AdamW([dict(params=[p for p in net.enc.parameters() if p.requires_grad],lr=2e-5),dict(params=[p for k,p in net.named_parameters() if not k.startswith("enc.")],lr=4e-4)],weight_decay=.02)
        base=validate(net,cal,dev);best=None;state=None;history=[]
        for ep in range(4):
            net.train();net.enc.eval();order=rng.permutation(len(fit));losses=[]
            for st in range(0,len(order),4):
                opt.zero_grad(set_to_none=True);ix=order[st:st+4]
                for j in ix:
                    loss=warm_loss(net,fit[j],dev)
                    if loss is None:continue
                    assert torch.isfinite(loss);(loss/len(ix)).backward();losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],2.);opt.step()
            key=validate(net,cal,dev);r=dict(epoch=ep+1,mean_loss=float(np.mean(losses)),epa_cal_macro_identity=key[0],epa_cal_identity=key[1]);history.append(r);emit("DIRECT_EPOCH",arm=name,**r)
            if best is None or key>best:
                best=key;state={k:p.detach().cpu().contiguous().clone() for k,p in net.named_parameters() if p.requires_grad}
        assert state
        from safetensors.torch import save_file
        save_file(state,str(path)+".safetensors")
        evo.atomic(Path(str(path)+".json"),dict(arm=name,status="completed",base_identity=base,selected_identity=best,history=history,release_approved=False))
    except Exception as e:
        evo.atomic(Path(str(path)+".json"),dict(arm=name,status="failed",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(e.__traceback__)[-4:]],release_approved=False))
def prepare(pool,root):
    # EpaDB alone trains encoders, preserving all L2 OOF speaker independence.
    assert torch.cuda.device_count()==2
    excluded={hashlib.sha256(np.asarray(r[2],dtype="<i2").tobytes()).hexdigest() for r in pool}
    external=epa_bank(root/"epa",excluded,cap=64)
    speakers=sorted({r[2] for r in external},key=lambda s:hashlib.sha256(("epa-cascade:"+s).encode()).digest())
    held=set(speakers[:max(5,len(speakers)//5)])
    fit=[r for r in external if r[2] not in held];cal=[r for r in external if r[2] in held]
    assert not {r[2] for r in fit}&{r[2] for r in cal}
    emit("DIRECT_SUPPORT",source="EpaDB external adaptation",fit_clips=len(fit),cal_clips=len(cal),fit_speakers=len(speakers)-len(held),cal_speakers=len(held))
    api=HfApi(token=False);folders={}
    for name,repo,rev in [("xlsr","facebook/wav2vec2-xlsr-53-espeak-cv-ft","2c733782da5604684829819a5eb744c193fe9398"),("hubert","facebook/hubert-base-ls960",None)]:
        info=api.model_info(repo,revision=rev,files_metadata=True);license=info.card_data.to_dict().get("license") if info.card_data else None
        assert not info.gated and not info.private and license in ("apache-2.0","mit")
        emit("DIRECT_SOURCE",encoder=repo,revision=info.sha,license=license)
        folders[name]=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
    ctx=mp.get_context("spawn");jobs=[ctx.Process(target=adapt_worker,args=(i,k,folders[k],fit,cal,str(root))) for i,k in enumerate(folders)]
    for j in jobs:j.start()
    for j in jobs:j.join()
    models=[];reports=[]
    from safetensors.torch import load_file
    for i,k in enumerate(folders):
        r=json.loads((root/(k+".json")).read_text());reports.append(r)
        assert r["status"]=="completed",r.get("error_type")
        net=evo.Net(folders[k],4,False)
        state=load_file(str(root/(k+".safetensors")))
        assert set(state)=={n for n,p in net.named_parameters() if p.requires_grad}
        net.load_state_dict(state,strict=False);net.to(f"cuda:{i}").eval()
        models.append(net)
    return models,reports
def hidden(models,pcm):
    x=pcm.astype("f")/32768.;x=(x-x.mean())/max(x.std(),1e-5)
    out=[]
    with torch.inference_mode():
        for i,net in enumerate(models):
            z,_=net(torch.from_numpy(x).to(f"cuda:{i}"))
            out.append(torch.cat([z,net.phone(z).log_softmax(1),net.attr(z).sigmoid()],1).cpu().numpy())
    assert len(out[0])==len(out[1])
    return np.concatenate(out,axis=1)
