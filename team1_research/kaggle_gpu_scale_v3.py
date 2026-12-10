"""Expanded L2-ARCTIC research: up to all 3599 manually annotated clips; only fully known, canonical-matched utterances admitted.
Research-only; no audio, features or learned weights exported.
Only aggregate metrics; development cohort reused, not acceptance.
"""
import argparse,gc,json,math,multiprocessing as mp,os,tempfile,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel
import sequence_multitask_ctc as base

WAVLM_PIN="4c66d4806a428f2e922ccfa1a962776e232d487b"
ARMS=[
 ("h6_obs","hubert",6,"obs"),
 ("h8_obs","hubert",8,"obs"),
 ("h6_contrast","hubert",6,"contrast"),
 ("h6_multitask","hubert",6,"multitask"),
 ("w4_warm","wavlm",4,"warm"),
 ("w6_warm","wavlm",6,"warm"),
 ("h_lora16","hubert",0,"lora16"),
 ("h_lora32","hubert",0,"lora32"),
]
class LoRA(nn.Module):
    def __init__(self,layer,rank=8):
        super().__init__()
        self.base=layer
        for p in layer.parameters():p.requires_grad=False
        self.a=nn.Linear(layer.in_features,rank,bias=False)
        self.b=nn.Linear(rank,layer.out_features,bias=False)
        nn.init.kaiming_uniform_(self.a.weight,a=math.sqrt(5));nn.init.zeros_(self.b.weight)
        self.scale=2.
    def forward(self,x):
        return self.base(x)+self.b(self.a(x))*self.scale

class Model(nn.Module):
    def __init__(self,folder,kind,layers,mode):
        super().__init__()
        if kind=="hubert":
            m=base.Model(folder,"obs")
            self.enc=m.enc;self.obs=m.obs
            self.stride=m.stride;self.rec=m.rec
        else:
            self.enc=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
                 use_safetensors=Path(folder,"model.safetensors").exists(),weights_only=True)
            self.obs=nn.Linear(self.enc.config.hidden_size,40)
            self.stride,self.rec=1,1
            for k,s in zip(self.enc.config.conv_kernel,self.enc.config.conv_stride):
                self.rec+=(k-1)*self.stride;self.stride*=s
        for p in self.enc.parameters():p.requires_grad=False
        if layers:
            for layer in self.enc.encoder.layers[-layers:]:
                for p in layer.parameters():p.requires_grad=True
        if mode.startswith("lora"):
            for layer in self.enc.encoder.layers:
                for name in ("q_proj","v_proj"):
                    setattr(layer.attention,name,LoRA(getattr(layer.attention,name),int(mode[4:])))
        self.can=nn.Linear(self.enc.config.hidden_size,40)
        self.err=nn.Linear(self.enc.config.hidden_size,157)
        for p in list(self.can.parameters())+list(self.err.parameters()):p.requires_grad=mode=="multitask"
        self.attr=nn.Linear(self.enc.config.hidden_size,len(base.GROUPS))
        self.proj=nn.Linear(self.enc.config.hidden_size,96,bias=False)
        for p in self.attr.parameters():p.requires_grad=mode in ("attributes","multitask")
        for p in self.proj.parameters():p.requires_grad=mode in ("contrast","multitask")
    def forward(self,x,mask):
        dev=self.obs.weight.device
        z=self.enc(x.to(dev),attention_mask=mask.to(dev)).last_hidden_state
        return self.obs(z),self.can(z),self.err(z),z
    def lengths(self,lens):
        return (lens-self.rec)//self.stride+1

def ctc_loss(o,lens,seqs,focal=False):
    target=torch.tensor([p for s in seqs for p in s],dtype=torch.long,device=o.device)
    lengths=torch.tensor([len(s) for s in seqs],dtype=torch.long)
    assert all(len(s)+sum(a==b for a,b in zip(s,s[1:]))<=int(t) for s,t in zip(seqs,lens))
    raw=F.ctc_loss(o.float().log_softmax(-1).transpose(0,1),target,lens,lengths,
                   blank=0,reduction="none",zero_infinity=False)
    nll=raw/lengths.to(o.device)
    # Focal-inspired sequence difficulty weighting using length-normalized
    # CTC NLL, not a published exact focal-CTC reproduction.
    if focal:nll=nll*(-torch.expm1(-nll.detach())).square()
    return nll.mean()

def centers(net,z,rows,lens):
    zs=[];ys=[];owners=[]
    for i,r in enumerate(rows):
        for lo,hi,y in r[8]:
            c=int(round(((lo+hi)/2*16000-(net.rec-1)/2)/net.stride))
            if 0<=c<int(lens[i]):
                zs.append(z[i,c]);ys.append(y);owners.append(i)
    if not zs:return None
    return torch.stack(zs),torch.tensor(ys,device=z.device),torch.tensor(owners,device=z.device)

def contrast(x,y,owner):
    q=F.normalize(x.float(),dim=1)
    scores=q@q.T/.1
    eligible=owner[:,None]!=owner[None,:]
    pos=(y[:,None]==y[None,:])&eligible
    valid=pos.any(1)
    if not valid.any():return q.sum()*0.
    scores=scores.masked_fill(~eligible,-torch.inf)
    denom=torch.logsumexp(scores[valid],dim=1)
    positive=torch.where(pos[valid],scores[valid],0.).sum(1)/pos[valid].sum(1)
    return (denom-positive).mean()

def score(m):
    f=[]
    for k in ("sub","del","ins"):
        v=m["events"][k];den=2*v["tp"]+v["fp"]+v["fn"]
        if v["events"]:f.append(2*v["tp"]/max(1,den))
    return (float(np.mean(f)) if f else 0.,-m["observed_phone_error_rate"])

def batches(rows,rng):
    # Shuffle bounded buckets, then group by length to avoid padding waste.
    ids=rng.permutation(len(rows));out=[]
    for st in range(0,len(ids),32):
        g=sorted(ids[st:st+32],key=lambda i:len(rows[i][2]))
        out.extend([g[j:j+2] for j in range(0,len(g),2)])
    rng.shuffle(out)
    return out

def atomic(path,r):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(r,indent=2,allow_nan=False));tmp.replace(path)

def train(gpu,arm,folder,parts,out,epochs,deadline):
    name,kind,layers,mode=arm;dev=torch.device(f"cuda:{gpu}")
    torch.manual_seed(762);rng=np.random.default_rng(762)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats(dev)
    net=Model(folder,kind,layers,mode).to(dev);rows=parts["fit"]
    trainable={k:p for k,p in net.named_parameters() if p.requires_grad}
    enc=[p for k,p in trainable.items() if k.startswith("enc.")]
    head=[p for k,p in trainable.items() if not k.startswith("enc.")]
    opt=torch.optim.AdamW([{"params":enc,"lr":1e-4 if mode.startswith("lora") else 2e-5},
                          {"params":head,"lr":3e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler("cuda")
    path=Path(out)/f"stage3_{name}.json"
    r={"arm":name,"encoder":kind,"layers":layers,"objective":mode,"gpu":gpu,"seed":762,
       "trainable":sum(p.numel() for p in trainable.values()),"epochs":[],"release_approved":False,
       "status":"running","cohort":"shared reused speaker-separated development"}
    print("STAGE3_START",name,"gpu",gpu,"params",r["trainable"],flush=True)
    # Repair random WavLM CTC head with human observed-phone centers.
    if mode=="warm":
        net.eval()
        warmopt=torch.optim.AdamW(net.obs.parameters(),lr=1e-3)
        for _ in range(3):
            for ix in batches(rows,rng):
                if time.monotonic()>deadline-180:break
                rr=[rows[i] for i in ix];x,mask,l=base.batch(rr);lens=net.lengths(l)
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
                    _,_,_,z=net(x,mask)
                    a=centers(net,z,rr,lens)
                if a is None:continue
                h,y,_=a
                logits=net.obs(h.float())[:,1:]
                loss=F.cross_entropy(logits,y)
                warmopt.zero_grad();loss.backward();warmopt.step()
        r["warmup"]="3 passes of human observed phone centers, fit speakers only"
    best=None;state=None;stale=0
    for ep in range(epochs):
        if time.monotonic()>deadline-120:break
        net.train();net.enc.eval();opt.zero_grad(set_to_none=True)
        losses=[];nsteps=0;bs=batches(rows,rng);interrupted=False
        for j,ix in enumerate(bs):
            if time.monotonic()>deadline-90:interrupted=True;break
            rr=[rows[i] for i in ix];x,mask,l=base.batch(rr);lens=net.lengths(l)
            with torch.autocast("cuda",dtype=torch.float16):
                o,can,err,z=net(x,mask)
            loss=ctc_loss(o,lens,[v[4] for v in rr],mode=="focal")
            if mode=="multitask":
                loss=loss+.3*ctc_loss(can,lens,[v[3] for v in rr])+.3*ctc_loss(err,lens,[v[5] for v in rr])
            if mode in ("attributes","contrast","multitask"):
                a=centers(net,z,rr,lens)
                if a is not None:
                    h,y,own=a
                    if mode in ("attributes","multitask"):
                        loss=loss+.2*F.binary_cross_entropy_with_logits(net.attr(h.float()),base.ATTR.to(dev)[y])
                    if mode in ("contrast","multitask"):loss=loss+.15*contrast(net.proj(h.float()),y,own)
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
            block=min(4,len(bs)-(j//4)*4)
            scaler.scale(loss/block).backward()
            if (j+1)%4==0 or j+1==len(bs):
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(list(trainable.values()),2.)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);nsteps+=1
            losses.append(float(loss.detach().cpu()))
        if interrupted:break
        m=base.evaluate(net,parts["cal"]);s=score(m)
        info={"epoch":ep+1,"loss":float(np.mean(losses)),"optimizer_steps":nsteps,
              "cal":m,"selection_macro_f1":s[0],"seconds":round(time.monotonic()-start,2)}
        r["epochs"].append(info)
        if best is None or s>best:
            best=s;state={k:p.detach().cpu().clone() for k,p in trainable.items()}
            r["selected_epoch"]=ep+1;stale=0
        else:stale+=1
        atomic(path,r);print("STAGE3_EPOCH",name,json.dumps(info,allow_nan=False),flush=True)
        if stale>=2:break
    if state is None:r["status"]="budget_blocked"
    else:
        with torch.no_grad():
            for k,p in trainable.items():p.copy_(state[k].to(dev))
        r["best_cal_macro_f1"]=best[0]
        r["development"]=base.evaluate(net,parts["dev"])
        r["status"]="completed"
    r["seconds"]=round(time.monotonic()-start,2)
    r["peak_vram_mib"]=round(torch.cuda.max_memory_allocated(dev)/2**20)
    atomic(path,r)
    print("STAGE3_END",name,r["status"],r["seconds"],flush=True)

def worker(gpu,queue,folders,parts,out,epochs,deadline):
    torch.set_num_threads(2);torch.cuda.set_device(gpu)
    while time.monotonic()<deadline-180:
        arm=queue.get()
        if arm is None:return
        try:train(gpu,arm,folders[arm[1]],parts,out,epochs,deadline)
        except Exception as e:
            atomic(Path(out)/f"stage3_{arm[0]}.json",{"arm":arm[0],"status":"failed","error_type":type(e).__name__,"release_approved":False})
            print("STAGE3_FAILED",arm[0],type(e).__name__,flush=True)
        finally:gc.collect();torch.cuda.empty_cache()

def selftest():
    m=nn.Linear(3,4);x=torch.randn(2,3)
    assert torch.equal(m(x),LoRA(m)(x))
    v=contrast(torch.randn(4,3),torch.tensor([1,2,1,2]),torch.tensor([0,0,1,1]))
    assert torch.isfinite(v)
    assert len(batches([("","",np.zeros(i+1)) for i in range(17)],np.random.default_rng(762)))==9
    base.selftest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--cap",type=int,default=150);p.add_argument("--epochs",type=int,default=5);p.add_argument("--minutes",type=int,default=100);p.add_argument("--selftest",action="store_true");a=p.parse_args()
    selftest()
    if a.selftest:return
    assert torch.cuda.device_count()==2 and 8<=a.cap<=150 and 1<=a.epochs<=8 and 10<=a.minutes<=110
    deadline=time.monotonic()+60*a.minutes
    a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="speechlab-stage2-") as tmp:
        parts=base.collect(Path(tmp),a.cap)
        assert all(not set(r[1] for r in parts[x])&set(r[1] for r in parts[y]) for x,y in (("fit","cal"),("fit","dev"),("cal","dev")))
        folders={"hubert":snapshot_download("Peacockery/hubert-base-phoneme-en",revision=base.PIN,
          allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"]),
          "wavlm":snapshot_download("microsoft/wavlm-base-plus",revision=WAVLM_PIN,
          allow_patterns=["config.json","model.safetensors","pytorch_model.bin","preprocessor_config.json"])}
        ctx=mp.get_context("spawn");q=ctx.Queue()
        for arm in ARMS:q.put(arm)
        for _ in range(2):q.put(None)
        jobs=[ctx.Process(target=worker,args=(i,q,folders,parts,str(a.out),a.epochs,deadline)) for i in range(2)]
        for j in jobs:j.start()
        for j in jobs:j.join(max(0,deadline+90-time.monotonic()))
        for j in jobs:
            if j.is_alive():j.terminate();j.join()
        report=[]
        for arm in ARMS:
            path=a.out/f"stage3_{arm[0]}.json"
            r=json.loads(path.read_text()) if path.exists() else {"arm":arm[0],"status":"not_started_budget","release_approved":False}
            if r["status"]=="running":r["status"]="interrupted_budget"
            report.append(r)
        complete=[r for r in report if r["status"]=="completed"]
        chosen=max(complete,key=lambda r:r["best_cal_macro_f1"])["arm"] if complete else None
        atomic(a.out/"stage3_summary.json",{"arms":report,"selected_by_cal_only":chosen,"completed":len(complete),
            "scope":"screening only; WavLM frame-supervised head warmup versus pretrained HuBERT head; max 150 annotated clips per speaker; no final test or deployment","release_approved":False})
        print("STAGE3_COMPLETE",len(complete),"of",len(ARMS),"selected_by_cal",chosen,flush=True)
        if not complete:raise SystemExit(1)
if __name__=="__main__":main()
