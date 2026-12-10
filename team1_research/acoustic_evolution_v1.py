"""Acoustic Evolution V1: bounded end-to-end supervised pilot.
Context-aware CTC-inspired ablations, not exact published EnCTC/LP/OCD.
CTC on fully annotated observed sequences; automatic-span diagnosis on
matched known slots. Gold annotations supervise fit only. No export.
"""
import argparse,collections,copy,gc,hashlib,json,math,tempfile,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score
from transformers import AutoModel
from huggingface_hub import HfApi,snapshot_download
import sequence_multitask_ctc as base
from kaggle_per_frame_v1 import update,report
from full_l2_target_experts import tree,sha_file
from learner_boundary_experts import parse,SPLIT
from verifier_thresholds import select_threshold
from decisionlab_score_audit import stats
def emit(tag,**kw):print(tag,json.dumps(kw,allow_nan=False),flush=True)
def atomic(path,r):
    t=path.with_suffix(".tmp");t.write_text(json.dumps(r,allow_nan=False));t.replace(path)
def collect(root,cap):
    data=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        good=[]
        for g,a,w in sorted(clips,key=lambda t:hashlib.sha256(("evo-v1:"+t[0].stem).encode()).digest()):
            if len(good)>=cap:break
            gold=parse(g.read_text(encoding="utf-8-sig"));auto=parse(a.read_text(encoding="utf-8-sig"));lab=base.labels(gold,auto)
            if lab is None:audit["unknown_or_unmatched"]+=1;continue
            h=sha_file(w)
            if h in seen:
                assert seen[h]==sp;continue
            seen[h]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:continue
            x=x.astype("f")/32768.
            if sr!=16000:
                q=math.gcd(sr,16000);x=resample_poly(x,16000//q,sr//q).astype("f")
            dur=len(x)/16000
            if not .5<=dur<=9 or not np.isfinite(x).all() or x.std()<1e-5:continue
            if max(len(lab[1]),len(lab[0]))*2>=len(x)//320:continue
            slots=[]
            for r,t in zip([v for v in gold if v[3]!="insertion"],auto):
                _,e,y,k,l,u=r;al,au=t[4:]
                if k not in ("none","substitution") or min(e,y)<0:continue
                if not(0<=l<u<=dur+.0001 and 0<=al<au<=dur+.0001 and min(u-l,au-al)>=.02):continue
                slots.append((e,y,l,min(u,dur),al,min(au,dur)))
            if not slots:continue
            x=(x-x.mean())/max(x.std(),1e-5)
            good.append((h,sp,x,*lab,slots))
        data.extend(good);emit("DIRECT_DATA_PROGRESS",speakers=len(set(r[1] for r in data)),clips=len(data))
    parts={k:[r for r in data if SPLIT[r[1]]==k] for k in ("fit","cal","dev")}
    assert [len({r[1] for r in parts[k]}) for k in parts]==[12,6,6]
    emit("DIRECT_SUPPORT",splits={k:dict(clips=len(v),slots=sum(len(r[-1]) for r in v),errors=sum(sum(e!=y for e,y,*_ in r[-1]) for r in v)) for k,v in parts.items()},audit=dict(audit))
    return parts
class Net(nn.Module):
    def __init__(self,folder,depth,context):
        super().__init__()
        self.enc=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=Path(folder,"model.safetensors").exists(),weights_only=True,attn_implementation="eager")
        for p in self.enc.parameters():p.requires_grad=False
        if depth:
            for layer in self.enc.encoder.layers[-depth:]:
                for p in layer.parameters():p.requires_grad=True
        d=self.enc.config.hidden_size
        self.proj=nn.Sequential(nn.Linear(d,128),nn.LayerNorm(128),nn.GELU())
        self.ctx=nn.Conv1d(128,128,3,padding=1) if context else None
        self.obs=nn.Linear(128,40);self.phone=nn.Linear(128,39)
        self.attr=nn.Linear(128,base.ATTR.shape[1])
        self.det=nn.Sequential(nn.Linear(128+39,64),nn.GELU(),nn.Linear(64,1))
        self.rf=self.stride=1
        for k,s in zip(self.enc.config.conv_kernel,self.enc.config.conv_stride):self.rf+=(k-1)*self.stride;self.stride*=s
    def forward(self,x):
        z=self.proj(self.enc(x[None,:]).last_hidden_state[0])
        if self.ctx is not None:z=z+.2*F.gelu(self.ctx(z.T[None,:,:])[0].T)
        return z,self.obs(z)
    def slot(self,z,r,gold=False):
        t=(torch.arange(len(z),device=z.device)*self.stride+(self.rf-1)/2)/16000
        v=[]
        for e,y,l,h,al,ah in r[-1]:
            lo,hi=(l,h) if gold else (al,ah);ix=(t>=lo)&(t<hi)
            if not ix.any():ix=(torch.arange(len(t),device=t.device)==(t-(lo+hi)/2).abs().argmin())
            v.append(z[ix].mean(0))
        q=torch.stack(v);e=torch.tensor([p[0] for p in r[-1]],device=z.device);y=torch.tensor([p[1] for p in r[-1]],device=z.device)
        return self.phone(q),self.det(torch.cat([q,F.one_hot(e,39).float()],1)).flatten(),self.attr(q),q,e,y
def ctc(o,seq):
    ids=torch.tensor(seq,dtype=torch.long,device=o.device);T=len(o)
    assert len(seq)+sum(a==b for a,b in zip(seq,seq[1:]))<=T
    return F.ctc_loss(o.float().log_softmax(-1)[:,None,:],ids,torch.tensor([T]),torch.tensor([len(seq)]),blank=0,reduction="mean",zero_infinity=False)
def entropy(o):
    # Frame entropy proxy for reduced posterior peakiness; not path entropy EnCTC.
    lp=o.log_softmax(-1);return -(lp.exp()*lp).sum(1).mean()
def loss_for(net,r,mode,prior,dev,ep,teacher=None,hard=False):
    x=torch.from_numpy(r[2]).to(dev);z,o=net(x);L=ctc(o,r[4])
    p,d,a,h,e,y=net.slot(z,r,gold=(mode=="curriculum" and ep==0))
    err=e!=y;lp=p.log_softmax(1)
    L=L+.7*F.cross_entropy(p,y)+.5*(F.binary_cross_entropy_with_logits(d,err.float(),reduction="none")*torch.where(err,3.,1.)).mean()
    if mode in ("entropy","entropy_prior","entropy_context","all_context"):L=L-.06*entropy(o)
    if mode in ("prior","entropy_prior","all_context"):
        marginal=o.softmax(-1)[:,1:].mean(0);marginal=marginal/marginal.sum().clamp_min(1e-8)
        L=L+.06*(prior*(prior.log()-marginal.clamp_min(1e-8).log())).sum()
    if mode in ("multitask","attr_frame","attr_ctc","all_context","tail","cvar","contrast","triplet","ema","ema_select","curriculum","hard_curriculum","teacher_logits","teacher_features"):
        L=L+.25*F.binary_cross_entropy_with_logits(a,base.ATTR.to(dev)[y])
    if mode=="attr_frame":
        # Phone-derived attribute targets on annotated frames, not physical gold.
        vals=[];targets=[];t=(torch.arange(len(z),device=dev)*net.stride+(net.rf-1)/2)/16000
        for lo,hi,k in r[8]:
            m=(t>=lo)&(t<hi)
            if m.any():vals.append(net.attr(z[m]));targets.append(base.ATTR.to(dev)[k].expand(int(m.sum()),-1))
        if vals:L=L+.15*F.binary_cross_entropy_with_logits(torch.cat(vals),torch.cat(targets))
    if mode=="attr_ctc":
        # Each binary phonological attribute has a three-label CTC sequence:
        # blank=0, absent=1, present=2; repeated states preserved.
        for j in range(base.ATTR.shape[1]):
            v=base.ATTR[torch.tensor(r[4])-1,j].long().tolist()
            if len(v)+sum(a==b for a,b in zip(v,v[1:]))>len(z):continue
            q=net.attr(z)[:,j];logits=torch.stack([o[:,0],-q,q],1)
            L=L+.08/base.ATTR.shape[1]*ctc(logits,[k+1 for k in v])
    if mode in ("tail","cvar","hard_curriculum"):
        alt=p.masked_fill(F.one_hot(e,39).bool(),-1e4);s=alt.max(1).values-p.gather(1,e[:,None]).flatten()+d
        clean=s[~err];good=s[err]
        if len(clean):
            k=min(len(clean),max(1,math.ceil(.05*len(clean))))
            q=clean.topk(k).values
            if mode=="cvar":L=L+.4*F.softplus(q).mean()
            elif len(good):L=L+.35*F.softplus(q[None,:]-good[:,None]+.4).mean()
        if err.any():
            hit=p.gather(1,y[:,None]).flatten();wrong=p.masked_fill(F.one_hot(y,39).bool(),-1e4).max(1).values
            L=L+.3*F.softplus(wrong[err]-hit[err]+.3).mean()
    if mode in ("consistency","ema","ema_select","teacher_logits","teacher_features"):
        # Same audio, perturb waveform modestly. EMA is labeled consistency,
        # not unlabeled pseudo-labeling until an eligible independent pool exists.
        noise=torch.randn_like(x)*.015;z2,o2=net(x+noise)
        if teacher is not None:
            with torch.no_grad():zt,ot=teacher(x)
        else:zt,ot=z.detach(),o.detach()
        q=ot.detach().softmax(-1);mask=(q.max(1).values>=.9) if mode=="ema_select" else torch.ones(len(q),device=dev,dtype=torch.bool)
        if mask.any():L=L+.15*F.kl_div(o2[mask].log_softmax(-1),q[mask],reduction="batchmean")
        if mode=="teacher_features":L=L+.1*F.mse_loss(z2,zt.detach())
    return L,h,y
def evaluate(net,rows,device):
    net.eval();cnt=collections.Counter();ss=[];alts=[];es=[];ys=[];speakers=[];probs=[]
    with torch.inference_mode():
        for r in rows:
            z,o=net(torch.from_numpy(r[2]).to(device));update(cnt,r,base.greedy(o.cpu()))
            p,d,a,_,e,y=net.slot(z,r);q=p.softmax(1);q=q*torch.sigmoid(d)[:,None]
            q=q.masked_fill(F.one_hot(e,39).bool(),0.)
            v,k=q.max(1);ss.extend(v.cpu().numpy());alts.extend(k.cpu().numpy());es.extend(e.cpu().numpy());ys.extend(y.cpu().numpy());speakers.extend([r[1]]*len(e));probs.append(q.cpu().numpy())
    return dict(seq=report(cnt),score=np.asarray(ss),alt=np.asarray(alts),E=np.asarray(es),Y=np.asarray(ys),S=np.asarray(speakers),q=np.concatenate(probs))
def decision(c,d):
    res={}
    for key,p,r,far,obj in (("strict",.95,.60,.002,"recall"),("stage1",.80,.15,.002,"recall"),("recall50",0.,.50,1.,"precision"),("far002",0.,0.,.002,"recall")):
        ce=c["E"]!=c["Y"];cy=ce&(c["alt"]==c["Y"]);de=d["E"]!=d["Y"];dy=de&(d["alt"]==d["Y"])
        t=select_threshold(c["score"],cy,ce,ce.astype(int),c["S"],p,r,far,objective=obj,wilson_min=.8 if key=="strict" else 0.)
        res[key]=None if t is None else dict(threshold=t,cal=stats(c["score"],cy,ce,~ce,c["S"],t),dev=stats(d["score"],dy,de,~de,d["S"],t))
    return res
# Six context proxies + six depth comparisons + twelve advanced arms.
ARMS=[
 ("h_entropy","hubert",2,"entropy",False),("h_prior","hubert",2,"prior",False),("h_context","hubert",2,"plain",True),
 ("h_entropy_prior","hubert",2,"entropy_prior",False),("h_entropy_context","hubert",2,"entropy_context",True),("h_all_context","hubert",2,"all_context",True),
 *[(k+"_last"+str(d),k,d,"multitask",False) for k in ("wavlm","hubert") for d in (2,4,6)],
 ("h_attr_frame","hubert",2,"attr_frame",False),("h_attr_ctc","hubert",2,"attr_ctc",False),
 ("h_tail","hubert",2,"tail",False),("h_cvar","hubert",2,"cvar",False),
 ("h_crossspeaker_contrast","hubert",2,"contrast",False),("h_crossspeaker_triplet","hubert",2,"triplet",False),
 ("h_ema","hubert",2,"ema",False),("h_ema_select","hubert",2,"ema_select",False),
 ("h_curriculum","hubert",2,"curriculum",False),("h_hard_curriculum","hubert",2,"hard_curriculum",False),
 ("h_teacher_logits","hubert",2,"teacher_logits",False),("h_teacher_features","hubert",2,"teacher_features",False)]
def train(folder,arm,parts,prior,gpu,deadline,epochs):
    name,kind,depth,mode,context=arm;dev=f"cuda:{gpu}";torch.cuda.set_device(gpu);torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Net(folder,depth,context).to(dev);net.enc.eval()
    opt=torch.optim.AdamW([{"params":[p for p in net.enc.parameters() if p.requires_grad],"lr":2e-5},{"params":[p for k,p in net.named_parameters() if not k.startswith("enc.")],"lr":5e-4}],weight_decay=.02)
    teacher=None
    if mode in ("ema","ema_select","teacher_logits","teacher_features"):
        teacher=copy.deepcopy(net).eval()
        for p in teacher.parameters():p.requires_grad=False
    fit=parts["fit"];prior=prior.to(dev);history=[]
    for ep in range(epochs):
        net.train();net.enc.eval();order=rng.permutation(len(fit))
        if mode in ("curriculum","hard_curriculum") and ep==0:order=np.array(sorted(order,key=lambda j:sum(e!=y for e,y,*_ in fit[j][-1])/len(fit[j][-1])))
        opt.zero_grad(set_to_none=True);losses=[]
        for st in range(0,len(order),2):
            if time.monotonic()>deadline:raise TimeoutError("budget")
            rr=[fit[j] for j in order[st:st+2]]
            if mode in ("contrast","triplet") and len(rr)==2 and rr[0][1]==rr[1][1]:
                # Always compare across speakers, do not use evaluation speakers.
                ix=next(j for j in order if fit[j][1]!=rr[0][1]);rr[1]=fit[ix]
            L=0.;zs=[];ys=[];owners=[]
            for i,r in enumerate(rr):
                l,h,y=loss_for(net,r,mode,prior,dev,ep,teacher);L=L+l/len(rr);zs.append(h);ys.append(y);owners.append(torch.full_like(y,i))
            if mode in ("contrast","triplet") and len(rr)==2:
                h=F.normalize(torch.cat(zs),dim=1);y=torch.cat(ys);s=torch.cat(owners)
                sim=h@h.T;pos=(y[:,None]==y[None,:])&(s[:,None]!=s[None,:]);neg=(y[:,None]!=y[None,:])&(s[:,None]!=s[None,:]);ok=pos.any(1)&neg.any(1)
                if ok.any():
                    if mode=="triplet":L=L+.15*F.relu(.2+sim.masked_fill(~neg,-1e4).max(1).values[ok]-sim.masked_fill(~pos,1e4).min(1).values[ok]).mean()
                    else:
                        q=sim[ok]/.1;allowed=(pos|neg)[ok];L=L+.15*(torch.logsumexp(q.masked_fill(~allowed,-1e4),1)-(q*pos[ok]).sum(1)/pos[ok].sum(1)).mean()
            assert torch.isfinite(L)
            L.backward();torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],2.);opt.step();opt.zero_grad(set_to_none=True)
            if teacher is not None:
                with torch.no_grad():
                    for a,b in zip(teacher.parameters(),net.parameters()):
                        if b.requires_grad:a.mul_(.99).add_(b,alpha=.01)
            losses.append(float(L.detach()))
        history.append(float(np.mean(losses)));emit("DIRECT_EPOCH",arm=name,epoch=ep+1,loss=history[-1],trainable_encoder=sum(p.numel() for p in net.enc.parameters() if p.requires_grad))
    c=evaluate(net,parts["cal"],dev);d=evaluate(net,parts["dev"],dev)
    rec=dict(arm=name,status="completed",loss=history,cal_seq=c["seq"],dev_seq=d["seq"],policies=decision(c,d),release_approved=False)
    del net,opt,teacher;gc.collect();torch.cuda.empty_cache()
    return rec,c,d
def selftest():
    q=torch.randn(24,40,requires_grad=True);v=ctc(q,[1,2,2,3])-.06*entropy(q);v.backward();assert torch.isfinite(v) and torch.isfinite(q.grad).all()
    assert len(ARMS)==24
    base.selftest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--selftest",action="store_true");p.add_argument("--cap",type=int,default=24);p.add_argument("--minutes",type=int,default=125);a=p.parse_args()
    selftest()
    if a.selftest:return
    assert torch.cuda.device_count()==2 and tuple(map(int,torch.__version__.split("+")[0].split(".")[:2]))>=(2,6)
    torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+a.minutes*60
    with tempfile.TemporaryDirectory() as w:
        emit("DIRECT_STAGE",stage="collect")
        parts=collect(Path(w),a.cap)
        prior=np.bincount([v-1 for r in parts["fit"] for v in r[4]],minlength=39)+1;prior=torch.tensor(prior/prior.sum(),dtype=torch.float32)
        api=HfApi(token=False);folders={}
        for k,repo,rev in [("hubert","facebook/hubert-base-ls960",None),("wavlm","microsoft/wavlm-base-plus","4c66d4806a428f2e922ccfa1a962776e232d487b")]:
            info=api.model_info(repo,revision=rev,files_metadata=True)
            assert not info.gated and not info.private
            emit("DIRECT_SOURCE",encoder=repo,revision=info.sha)
            folders[k]=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
        reports=[];best=[]
        # Matched plain joint baseline with same actual encoder depth; count
        # separately from the requested 24 variants + one ensemble.
        queue=[("h_plain_control","hubert",2,"plain",False),("w_plain_control","wavlm",2,"plain",False),*ARMS]
        for j,arm in enumerate(queue):
            if time.monotonic()>deadline-150:
                reports.extend(dict(arm=q[0],status="not_started_budget",release_approved=False) for q in queue[j:]);break
            emit("DIRECT_STAGE",stage="train_"+arm[0])
            try:
                rec,c,d=train(folders[arm[1]],arm,parts,prior,j%2,deadline-90,2 if arm[3] in ("curriculum","hard_curriculum","ema","ema_select","teacher_logits","teacher_features") else 1)
                # Selection only by calibration low-FAR exact recall then AP.
                ce=c["E"]!=c["Y"];truth=ce&(c["alt"]==c["Y"]);gate=rec["policies"]["far002"]
                key=(gate["cal"]["recall"] if gate else 0.,float(average_precision_score(truth,c["score"])))
                best.append((key,arm[0],c,d));best.sort(key=lambda x:x[0],reverse=True);best=best[:3]
            except Exception as e:
                rec=dict(arm=arm[0],status="budget_interrupted" if isinstance(e,TimeoutError) else "failed",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,func=f.name,line=f.lineno) for f in traceback.extract_tb(e.__traceback__)[-4:]],release_approved=False)
                gc.collect();torch.cuda.empty_cache()
            reports.append(rec);emit("DIRECT_RESULT",**rec);atomic(a.out/"direct_summary.json",dict(status="partial",reports=reports,release_approved=False))
        if len(best)>=2:
            def combine(which):
                rows=[v[which] for v in best];ref=rows[0]
                assert all(np.array_equal(r["E"],ref["E"]) and np.array_equal(r["Y"],ref["Y"]) and np.array_equal(r["S"],ref["S"]) for r in rows)
                q=np.mean([r["q"] for r in rows],axis=0);return dict(ref,score=q.max(1),alt=q.argmax(1),q=q)
            rec=dict(arm="cal_selected_ensemble",status="completed",members=[v[1] for v in best],policies=decision(combine(2),combine(3)),release_approved=False)
        else:rec=dict(arm="cal_selected_ensemble",status="insufficient_completed",release_approved=False)
        reports.append(rec);emit("DIRECT_RESULT",**rec)
        # Report every arm, including budget-blocked and failed ones; success
        # means the screening process completed, not all planned arms passed.
        assert len(reports)==27 and any(r["status"]=="completed" for r in reports)
        atomic(a.out/"direct_summary.json",dict(status="completed",reports=reports,release_approved=False))
if __name__=="__main__":
    try:main()
    except Exception as e:
        emit("DIRECT_SAFE_ERROR",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,func=f.name,line=f.lineno) for f in traceback.extract_tb(e.__traceback__)[-5:]])
        raise SystemExit(1)
