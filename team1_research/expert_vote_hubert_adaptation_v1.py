"""Expert-vote HuBERT last-layer adaptation, private research only.
Fixed teacher CTC boundaries isolate representation changes. Fit speakers only.
No production artifacts or independent acceptance. Official SLR101 CC BY 4.0.
"""
import argparse,collections,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from expert_vote_training_v2 import data,posterior,MODEL,REV,PHONE,PID,norm,choose,emit,selftest
from expert_vote_acceptance_audit_v1 import evaluate

def load_model(device,folder):
    return AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).to(device).eval()

def prepare(records,device,folder):
    model=load_model(device,folder);ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    vocab=json.load(open(str(folder)+"/vocab.json"));ids={norm(k):j for k,j in vocab.items() if norm(k) in PID}
    assert set(ids)==set(PHONE) and len(set(ids.values()))==39
    tid=np.array([ids[p] for p in PHONE]);blank=model.config.pad_token_id
    bank={k:[] for k in ("fit","cal","dev")};audit=collections.Counter()
    for i,((part,sp,ref,y,avg),x) in enumerate(records):
        good=np.isfinite(y).all(1);inp=w=lp=None
        if x is not None:
            inp=ex(x,sampling_rate=16000,return_tensors="pt").input_values[0].numpy()
            with torch.inference_mode():
                lp=model(torch.from_numpy(inp)[None,:].to(device)).logits[0].float().log_softmax(-1).cpu().numpy()
            w=posterior(lp,tid[ref],blank)
            if w is None:audit[part+"_alignment_fail"]+=1
        else:audit[part+"_audio_missing"]+=1
        bank[part].append((sp,ref,y,good,inp,w,lp if part=="fit" else None))
        if (i+1)%500==0:emit("ADAPT_PREP_PROGRESS",utterances=i+1,total=len(records))
    assert sum(int(r[3].sum()) for rs in bank.values() for r in rs)==94445
    assert not ({r[0] for r in bank["fit"]}&{r[0] for r in bank["cal"]} or {r[0] for r in bank["fit"]}&{r[0] for r in bank["dev"]} or {r[0] for r in bank["cal"]}&{r[0] for r in bank["dev"]})
    emit("ADAPT_PREP",records={k:len(v) for k,v in bank.items()},slots={k:sum(int(r[3].sum()) for r in v) for k,v in bank.items()},audit=dict(audit),teacher_revision=REV)
    del model;torch.cuda.empty_cache()
    return bank,tid,blank

class Classifier(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,3))
    def forward(self,x):return self.net(x)

def batch_inputs(rs,device):
    xs=[torch.from_numpy(r[4]) for r in rs];length=torch.tensor([len(x) for x in xs],device=device)
    x=nn.utils.rnn.pad_sequence(xs,batch_first=True).to(device)
    mask=(torch.arange(x.shape[1],device=device)[None,:]<length[:,None]).long()
    return x,mask

def pooled(model,head,rs,device,tid,blank,training):
    x,mask=batch_inputs(rs,device)
    o=model(x,attention_mask=mask,output_hidden_states=True)
    logits=o.logits.float();hidden=o.hidden_states[-1].float()
    lens=model._get_feat_extract_output_lengths(mask.sum(1))
    preds=[];targets=[];positions=[];kls=[]
    for i,r in enumerate(rs):
        _,ref,y,good,_,w,teacher=r
        n=int(lens[i].item());assert w.shape[1]==n
        wt=torch.from_numpy(w).to(device);duration=wt.sum(1);wn=wt/duration[:,None].clamp_min(1e-8)
        h=wn@hidden[i,:n];p=wn@logits[i,:n].softmax(-1)
        expected=F.one_hot(torch.from_numpy(ref).to(device),39).float()
        ft=torch.cat((h,p[:,tid],p[:,blank,None],duration.clamp_min(.001).log()[:,None],expected),dim=1)
        valid=torch.from_numpy(good).to(device)&(duration>=.1)&torch.isfinite(ft).all(1)
        if valid.any():
            preds.append(head(ft[valid]));targets.append(torch.from_numpy(y).to(device)[valid]);positions.append((i,valid.cpu().numpy()))
        if training and teacher is not None:
            old=torch.from_numpy(teacher).to(device)
            assert old.shape==logits[i,:n].shape
            kls.append(F.kl_div(logits[i,:n].log_softmax(-1),old.exp(),reduction="batchmean"))
    if not preds:return None,None,positions,None
    return torch.cat(preds),torch.cat(targets),positions,torch.stack(kls).mean() if kls else None

def loss_fn(logits,y,kl):
    ce=-(y*logits.log_softmax(-1)).sum(-1);L=(ce*(1+3*y[:,0]+.8*y[:,1])).mean()
    p=logits.softmax(-1)[:,0];clean=y[:,0]==0;err=y[:,0]>=.6;accent=clean&(y[:,1]>0)
    if clean.any():
        hard=p[clean].topk(max(1,int(clean.sum().item()*.05))).values
        L=L+.5*hard.mean()
        if err.any():L=L+.3*F.softplus(hard[None,:]-p[err][:,None]+.2).mean()
    if accent.any():L=L+.25*p[accent].mean()
    if kl is not None:L=L+.5*kl
    return L

def groups(rs,batch,seed):
    ids=[i for i,r in enumerate(rs) if r[4] is not None and r[5] is not None]
    ids.sort(key=lambda i:len(rs[i][4]))
    batches=[ids[i:i+batch] for i in range(0,len(ids),batch)]
    random.Random(seed).shuffle(batches)
    return batches

def score(model,head,rs,device,tid,blank,batch):
    head.eval();model.eval()
    qs=[np.full(len(r[1]),-np.inf) for r in rs]
    with torch.inference_mode():
        for ids in groups(rs,batch,762):
            z,_,pos,_=pooled(model,head,[rs[i] for i in ids],device,tid,blank,False)
            if z is None:continue
            q=z.softmax(-1)[:,0].cpu().numpy();off=0
            for j,v in pos:
                n=int(v.sum());qs[ids[j]][v]=q[off:off+n];off+=n
            assert off==len(q)
    return (np.concatenate([r[2][r[3]] for r in rs]),np.concatenate([q[r[3]] for q,r in zip(qs,rs)]),np.concatenate([np.repeat(r[0],int(r[3].sum())) for r in rs]),np.concatenate([r[1][r[3]] for r in rs]))

def run_arm(depth,folder,bank,tid,blank,device,epochs,batch,out):
    torch.manual_seed(762);model=load_model(device,folder)
    for p in model.parameters():p.requires_grad_(False)
    layers=model.hubert.encoder.layers;assert len(layers)==12
    if depth:
        for layer in layers[-depth:]:
            for p in layer.parameters():p.requires_grad_(True)
    head=Classifier(model.config.hidden_size+80).to(device)
    # Keep encoder eval to avoid stochastic layerdrop/masking; gradients still enabled.
    head_params=list(head.parameters());enc_params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":head_params,"lr":.001},{"params":enc_params,"lr":1e-5}],weight_decay=.02)
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    probe=enc_params[0].detach().clone() if enc_params else None
    arm="frozen_control" if depth==0 else "last_"+str(depth)
    emit("ADAPT_ARM",arm=arm,encoder_trainable=sum(p.numel() for p in enc_params),head_trainable=sum(p.numel() for p in head_params),epochs=epochs,device=str(device))
    for ep in range(epochs):
        head.train();model.eval();total=0.;steps=0;slots=0;grad_steps=0
        for ids in groups(bank["fit"],batch,762+ep):
            rs=[bank["fit"][i] for i in ids];opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=device.type=="cuda"):
                z,y,_,kl=pooled(model,head,rs,device,tid,blank,True)
                if z is None:continue
                L=loss_fn(z.float(),y.float(),kl if depth else None)
            assert torch.isfinite(L)
            scaler.scale(L).backward();scaler.unscale_(opt)
            if enc_params and any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().max()>0) for p in enc_params[:4]):grad_steps+=1
            torch.nn.utils.clip_grad_norm_(head_params+enc_params,1.)
            scaler.step(opt);scaler.update();steps+=1;slots+=len(y);total+=float(L.detach())
        assert steps>0 and (not depth or grad_steps>0)
        emit("ADAPT_EPOCH",arm=arm,epoch=ep+1,epochs=epochs,steps=steps,slots=slots,loss=total/steps,encoder_gradient_steps=grad_steps)
    delta=float((enc_params[0].detach()-probe).abs().max().cpu()) if depth else 0.
    assert not depth or delta>0
    cy,cq,cs,cp=score(model,head,bank["cal"],device,tid,blank,batch)
    dy,dq,ds,dp=score(model,head,bank["dev"],device,tid,blank,batch)
    strict,front=choose(cy,cq)
    r=dict(arm=arm,status="completed",epochs=epochs,encoder_trainable=sum(p.numel() for p in enc_params),encoder_weight_max_delta=delta,strict_threshold=strict,frontier_threshold=front,release_approved=False)
    for k,y,q,s,p in (("cal",cy,cq,cs,cp),("dev",dy,dq,ds,dp)):
        for policy,t in (("strict",strict),("frontier",front)):
            r[k+"_"+policy]=evaluate(y,q,s,p,t,bootstrap=500)
    # Private Kaggle output: trainable tensors only; never distribute automatically.
    from safetensors.torch import save_file
    weights={("encoder."+k):v.detach().cpu().contiguous() for k,v in model.named_parameters() if v.requires_grad}
    weights.update({("head."+k):v.detach().cpu().contiguous() for k,v in head.state_dict().items()})
    path=out/(arm+".safetensors");save_file(weights,str(path))
    with path.open("rb") as f:r["private_checkpoint_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    r["private_checkpoint_bytes"]=path.stat().st_size
    emit("ADAPT_RESULT",arm=arm,epochs=epochs,encoder_trainable=r["encoder_trainable"],encoder_weight_max_delta=delta,dev_frontier=r["dev_frontier"]["total"],dev_strict=r["dev_strict"]["total"],release_approved=False)
    del opt,model,head,weights;torch.cuda.empty_cache()
    return r

def smoke():
    selftest()
    z=torch.randn(6,3,requires_grad=True)
    y=torch.tensor([[1.,0,0],[.6,.2,.2],[0,1.,0],[0,0,1.],[.2,.4,.4],[0,0,1.]])
    loss=loss_fn(z,y,None);loss.backward();assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
    w=posterior(np.log(np.array([[.3,.5,.2],[.4,.2,.4],[.1,.7,.2]],dtype="f")),[1],0);assert w.shape==(1,3) and np.isfinite(w).all()
    emit("ADAPT_SMOKE",passed=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path);p.add_argument("--out",type=Path);p.add_argument("--epochs",type=int,default=4);p.add_argument("--batch",type=int,default=4);p.add_argument("--selftest",action="store_true");a=p.parse_args();smoke()
    if a.selftest:return
    assert torch.cuda.is_available(),"GPU required; do not run heavy adaptation on CPU"
    assert a.work and a.out and 1<=a.epochs<=8 and 1<=a.batch<=8
    torch.set_num_threads(2);device=torch.device("cuda");a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    emit("ADAPT_DEVICE",device=str(device),gpu=torch.cuda.get_device_name(0),gpu_count=torch.cuda.device_count())
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    records=data(a.work);bank,tid,blank=prepare(records,device,folder);del records
    reports=[]
    for depth in (0,2,4):
        reports.append(run_arm(depth,folder,bank,tid,blank,device,a.epochs,a.batch,a.out))
        result=dict(status="completed" if len(reports)==3 else "partial",reports=reports,device=str(device),release_approved=False,scope="same official reused development speakers; frozen teacher alignment; majority-error detection only; private candidate weights; no exact edit identity or product acceptance")
        (a.out/"adaptation_summary.json").write_text(json.dumps(result,allow_nan=False))
    emit("ADAPT_TERMINAL",arms=len(reports),release_approved=False)
if __name__=="__main__":main()
