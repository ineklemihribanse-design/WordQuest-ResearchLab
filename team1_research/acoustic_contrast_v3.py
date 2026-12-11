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
    z,o=net(torch.from_numpy(r[2]).to(dev));p,d,a,h,e,y=net.slot(z,r)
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
    # Direct canonical-versus-observed margin, balancing actual error types
    # instead of simply increasing the global error alarm.
    if hard:
        wrong=p.masked_fill(F.one_hot(e,39).bool(),-1e4)
        canonical=p.gather(1,e[:,None]).flatten()
        observed=p.gather(1,y[:,None]).flatten()
        if (~err).any():
            clean_gap=(wrong.max(1).values-canonical)[~err]
            worst=clean_gap.topk(max(1,math.ceil(.15*len(clean_gap)))).values
            L=L+.5*F.softplus(worst+.5).mean()
        if err.any():
            L=L+.65*F.softplus(canonical[err]-observed[err]+.5).mean()
    return L,h,e,y

def pair_loss(net,h,e,y,s):
    # Both anchors and comparison examples come exclusively from encoder-fit
    # utterances in this batch. Hard positive and plausible hard negative.
    h=F.normalize(h,dim=1);sim=h@h.T;cross=s[:,None]!=s[None,:]
    pos=(y[:,None]==y[None,:])&cross;neg=(y[:,None]!=y[None,:])&cross
    ok=pos.any(1)&neg.any(1)
    if not ok.any():return h.sum()*0,0
    ii=torch.nonzero(ok,as_tuple=False).flatten()
    pp=sim.masked_fill(~pos,1e4).argmin(1)[ii]
    # Expected phone confusions get a boost, without supplying prompt to pair head.
    priority=sim+.25*(y[None,:]==e[:,None]).float()
    nn=priority.masked_fill(~neg,-1e4).argmax(1)[ii]
    def compare(a,b):return net.pair(torch.cat([(a-b).abs(),a*b],1)).flatten()
    p=compare(h[ii],h[pp]);n=compare(h[ii],h[nn])
    return (F.softplus(-p)+F.softplus(n)+.5*F.softplus(n-p+.4)).mean(),int(len(ii))
def ref_verifier(net,fit,verifier,cal,devrows,device,deadline):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingClassifier
    from recall70_adapted_verifier import metric
    rng=np.random.default_rng(762);refbank=collections.defaultdict(list)
    net.eval()
    with torch.inference_mode():
        for r in fit:
            if time.monotonic()>deadline:raise TimeoutError("reference budget")
            z,_=net(torch.from_numpy(r[2]).to(device));_,_,_,h,e,y=net.slot(z,r)
            h=F.normalize(h,dim=1).cpu().numpy()
            for v,a,b in zip(h,e.cpu().numpy(),y.cpu().numpy()):
                if a==b:refbank[int(a),r[1]].append(v)
    refs=[]
    for k in range(39):
        arr=[]
        for (p,s),v in sorted(refbank.items()):
            if p==k:
                for ix in rng.choice(len(v),min(4,len(v)),replace=False):arr.append(v[ix])
        refs.append(torch.tensor(np.stack(arr),device=device) if arr else None)
    assert sum(v is not None for v in refs)==39
    def collect(rows):
        H=[];P=[];S=[];E=[];Y=[];Dt=[]
        with torch.inference_mode():
            for r in rows:
                if time.monotonic()>deadline:raise TimeoutError("reference query budget")
                z,_=net(torch.from_numpy(r[2]).to(device));p,d,_,h,e,y=net.slot(z,r)
                H.append(F.normalize(h,dim=1));P.append(p.softmax(1));Dt.append(d.sigmoid())
                E.extend(e.cpu().tolist());Y.extend(y.cpu().tolist());S.extend([r[1]]*len(e))
            h=torch.cat(H);p=torch.cat(P);dt=torch.cat(Dt);vals=[];cos=[]
            for q in refs:
                vs=[];ss=[]
                for v in h.split(192):
                    a=v[:,None,:].expand(len(v),len(q),128).reshape(-1,128)
                    b=q[None,:,:].expand(len(v),len(q),128).reshape(-1,128)
                    u=net.pair(torch.cat([(a-b).abs(),a*b],1)).reshape(len(v),len(q))
                    vs.append(u.topk(min(3,len(q)),1).values.mean(1));ss.append((v@q.T).topk(min(3,len(q)),1).values.mean(1))
                vals.append(torch.cat(vs));cos.append(torch.cat(ss))
            return np.stack([p.cpu().numpy(),torch.stack(vals,1).cpu().numpy(),torch.stack(cos,1).cpu().numpy()],axis=1),dt.cpu().numpy(),np.array(E),np.array(Y),np.array(S)
    def features(P,D,E):
        p,r,c=P[:,0],P[:,1],P[:,2];i=np.arange(len(E));order=[]
        for j in i:
            k=[]
            for a in np.r_[np.argsort(-p[j])[:5],np.argsort(-r[j])[:5],np.argsort(-c[j])]:
                if a!=E[j] and a not in k:k.append(int(a))
                if len(k)==8:break
            order.append(k)
        a=np.array(order);eye=np.eye(39,dtype="f");x=[]
        for k in range(8):
            j=a[:,k];x.append(np.c_[p[i,j],p[i,E],r[i,j],r[i,E],c[i,j],c[i,E],r[i,j]-r[i,E],c[i,j]-c[i,E],D,np.full(len(i),k),eye[E],eye[j]])
        X=np.stack(x,1).astype("f");raw=p[i[:,None],a]*D[:,None];hybrid=raw/(1+np.exp(-np.clip(X[:,:,6],-40,40)))
        return a,X,raw,hybrid
    packs=[collect(v) for v in (verifier,cal,devrows)];e,y,s=[p[2:] for p in packs][0];fx,cx,dx=[features(*p[:3]) for p in packs]
    order,X,*_=fx;truth=(order==y[:,None])&(e[:,None]!=y[:,None]);assert truth.sum()>8
    scores=[("base_product",cx[2],dx[2]),("reference_hybrid",cx[3],dx[3])]
    for kind in ("lr","hgb"):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=350)) if kind=="lr" else HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=5,random_state=762)
        m.fit(X.reshape(-1,X.shape[-1]),truth.ravel())
        v=[m.predict_proba(f[1].reshape(-1,X.shape[-1]))[:,1].reshape(len(f[0]),8) for f in (cx,dx)];scores.append((kind,*v))
    results=[]
    for tag,cc,dd in scores:
        def sel(q,f,p):
            i=np.arange(len(q));k=q.argmax(1);a=f[0][i,k];score=q[i,k];E,Y,S=p[2:];event=E!=Y;return score,a,E,Y,S,event,event&(a==Y)
        c=sel(cc,cx,packs[1]);d=sel(dd,dx,packs[2]);pol={}
        for name,pr,rr,far,obj in (("strict",.95,.70,.002,"recall"),("legacy_strict",.95,.60,.002,"recall"),("stage1",.8,.15,.002,"recall"),("far002",0.,0.,.002,"recall"),("recall50",0.,.50,1.,"precision"),("recall70",0.,.70,1.,"precision")):
            t=select_threshold(c[0],c[-1],c[-2],c[-2].astype(int),c[4],pr,rr,far,objective=obj,wilson_min=.8 if "strict" in name else 0.)
            pol[name]=None if t is None else dict(threshold=t,cal=metric(*c[:5],t),dev=metric(*d[:5],t))
        result=dict(arm=tag,policies=pol,dev_candidate_ceiling=float(((dx[0]==d[3][:,None]).any(1)&d[-2]).sum()/d[-2].sum()),ap=float(average_precision_score(d[-1],d[0])),release_approved=False)
        results.append(result);emit("DIRECT_FEATURES",**result)
    return results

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
        dev=f"cuda:{gpu}";net=evo.Net(folder,4,False).to(dev);net.enc.eval();net.pair=torch.nn.Sequential(torch.nn.Linear(256,64),torch.nn.GELU(),torch.nn.Linear(64,1)).to(dev)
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
        for ep in range(9):
            if time.monotonic()>deadline-180:break
            net.train();net.enc.eval();data=external if ep==0 else fit
            order=rng.permutation(len(data));losses=[];updates=0;interrupted=False
            opt.zero_grad(set_to_none=True)
            pair_updates=0
            for st in range(0,len(order),2):
                if time.monotonic()>deadline-180:interrupted=True;break
                ix=order[st:st+2];ls=[];hh=[];ee=[];yy=[];ss=[]
                for j in ix:
                    if ep==0:
                        loss=warm_loss(net,data[j],dev)
                        if loss is not None:ls.append(loss)
                    else:
                        loss,h,e,y=joint_loss(net,data[j],dev,ep>=2)
                        ls.append(loss);hh.append(h);ee.append(e);yy.append(y)
                        ss.append(torch.full_like(y,0 if data[j][1]==data[ix[0]][1] else 1))
                if ls:
                    loss=sum(ls)/len(ls)
                    if ep>0 and len(hh)==2:
                        pl,n=pair_loss(net,torch.cat(hh),torch.cat(ee),torch.cat(yy),torch.cat(ss));loss=loss+.35*pl;pair_updates+=n
                    assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(enc+head,2.);opt.step();updates+=1;losses.append(float(loss.detach()))
                opt.zero_grad(set_to_none=True)
                if st%200==0:emit("DIRECT_EPOCH",arm=name,epoch=ep,seen=st,total=len(data),gpu=gpu)
            if interrupted:break
            assert updates>0 and not torch.equal(initial,enc[-1].detach().cpu()),"no encoder updates"
            row=dict(epoch=ep,pair_anchors=pair_updates,source="EpaDB_train" if ep==0 else "L2_fit",clips=len(data),updates=updates,loss=float(np.mean(losses)))
            if ep>0:
                assert pair_updates>0,"no cross-speaker pair updates"
                c=evo.evaluate(net,parts["cal"],dev);key=(*cal_key(c),-c["seq"]["observed_phone_error_rate"]);row["cal_per"]=c["seq"]["observed_phone_error_rate"];row["cal_macro_f1"]=c["seq"]["exact_macro_f1"];row["cal_low_far_selection"]=list(key[:2])
                if best is None or key>best:
                    best=key;state={k:p.detach().cpu().clone() for k,p in net.named_parameters() if p.requires_grad};rec["selected_epoch"]=ep;stale=0
                else:stale+=1
            rec["epochs"].append(row);evo.atomic(path,rec);emit("DIRECT_EPOCH",arm=name,**row)
            if stale>=3:break
        if state is None:raise TimeoutError("no completed L2 epoch")
        with torch.no_grad():
            for k,p in net.named_parameters():
                if k in state:p.copy_(state[k].to(dev))
        c=evo.evaluate(net,parts["cal"],dev);d=evo.evaluate(net,parts["dev"],dev)
        rec.update(status="acoustic_completed",cal_seq=c["seq"],dev_seq=d["seq"],policies=evo.decision(c,d),peak_vram_mib=float(torch.cuda.max_memory_allocated(gpu)/2**20),seconds=time.monotonic()-start)
        evo.atomic(path,rec)
        rec["contrast_comparisons"]=ref_verifier(net,fit,verifier,parts["cal"],parts["dev"],dev,deadline-120)
        rec["status"]="completed"
    except Exception as e:
        rec.update(status="failed",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(e.__traceback__)[-4:]])
    evo.atomic(path,rec);emit("DIRECT_RESULT",**rec)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--selftest",action="store_true");p.add_argument("--cap",type=int,default=120);a=p.parse_args()
    evo.selftest()
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.pair=torch.nn.Linear(256,1)
    m=Toy();h=torch.randn(4,128);y=torch.tensor([0,1,0,1]);loss,n=pair_loss(m,h,y,y,torch.tensor([0,0,1,1]));assert n==4 and torch.isfinite(loss);loss.backward()
    if a.selftest:return
    assert torch.cuda.device_count()==2 and a.cap==120 and tuple(map(int,torch.__version__.split("+")[0].split(".")[:2]))>=(2,6)
    torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+260*60
    with tempfile.TemporaryDirectory(prefix="tri-edit-") as w:
        root=Path(w);l=root/"l2";l.mkdir()
        emit("DIRECT_STAGE",stage="L2_scale");parts=evo.collect(l,a.cap)
        assert len(parts["fit"])>=600
        emit("DIRECT_STAGE",stage="EpaDB_train");external=epa_bank(root/"epa",{r[0] for rows in parts.values() for r in rows})
        emit("DIRECT_STAGE",stage="encoder_admission");api=HfApi(token=False);folders={}
        for name,repo,rev in [("hubert","facebook/hubert-base-ls960",None)]:
            info=api.model_info(repo,revision=rev,files_metadata=True)
            license=info.card_data.to_dict().get("license") if info.card_data else None
            if info.private or info.gated or license not in ("apache-2.0","mit"):
                emit("DIRECT_SOURCE",encoder=repo,revision=info.sha,license=license,status="blocked_license_or_access")
                continue
            emit("DIRECT_SOURCE",encoder=repo,revision=info.sha,license=license)
            folders[name]=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
        assert folders,"no encoder passed license and access admission"
        emit("DIRECT_STAGE",stage="concurrent_two_gpu_training")
        ctx=mp.get_context("spawn");jobs=[ctx.Process(target=worker,args=(i,name,folders[name],parts,external,deadline,str(root))) for i,name in enumerate(folders)]
        for job in jobs:job.start()
        for job in jobs:job.join(max(0,deadline+60-time.monotonic()))
        for job in jobs:
            if job.is_alive():job.terminate();job.join()
        reports=[dict(arm=name,status="blocked_license_or_access",release_approved=False) for name in ("hubert",) if name not in folders]
        for name,job in zip(folders,jobs):
            f=root/("arm_"+name+".json")
            rec=json.loads(f.read_text()) if f.exists() else dict(arm=name,status="failed",exit_code=job.exitcode,release_approved=False)
            if rec["status"]=="running":rec["status"]="interrupted_budget"
            reports.append(rec)
        completed=sum(r["status"]=="completed" for r in reports)
        evo.atomic(a.out/"direct_summary.json",dict(status="completed" if completed else "failed",reports=reports,release_approved=False))
        assert completed,"no completed arms"
if __name__=="__main__":
    try:main()
    except Exception as e:
        emit("DIRECT_SAFE_ERROR",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(e.__traceback__)[-5:]])
        raise SystemExit(1)
