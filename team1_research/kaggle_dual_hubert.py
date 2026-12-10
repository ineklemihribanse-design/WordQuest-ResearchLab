"""Kaggle dual T4 controlled HuBERT adaptation; research only.
Same labeled data, seed, optimizer and OBS objective; 2 vs 4 trainable layers.
Only aggregate results are exported; audio and weights remain temporary.
"""
import argparse,json,math,multiprocessing as mp,os,tempfile,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from huggingface_hub import snapshot_download
import sequence_multitask_ctc as base

class GPUModel(base.Model):
    def __init__(self,folder,layers,device):
        super().__init__(folder,"obs")
        for p in self.enc.parameters():p.requires_grad=False
        for layer in self.enc.encoder.layers[-layers:]:
            for p in layer.parameters():p.requires_grad=True
        for head in (self.can,self.err,self.attr):
            for p in head.parameters():p.requires_grad=False
        self.to(device)
    def forward(self,x,mask):
        device=self.obs.weight.device
        return super().forward(x.to(device),mask.to(device))

def loss_ctc(logits,lens,seqs):
    target=torch.tensor([p for s in seqs for p in s],dtype=torch.long,device=logits.device)
    lengths=torch.tensor([len(s) for s in seqs],dtype=torch.long)
    if not all(len(s)+sum(a==b for a,b in zip(s,s[1:]))<=int(t) for s,t in zip(seqs,lens)):
        raise ValueError("CTC target longer than available frames")
    return F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),target,lens,lengths,blank=0,reduction="mean",zero_infinity=False)

def worker(gpu,layers,folder,parts,out,epochs):
    torch.set_num_threads(2);torch.cuda.set_device(gpu)
    device=torch.device(f"cuda:{gpu}");torch.manual_seed(762);rng=np.random.default_rng(762)
    net=GPUModel(folder,layers,device);rows=parts["fit"]
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    opt=torch.optim.AdamW([{"params":[p for p in net.enc.parameters() if p.requires_grad],"lr":2e-5},{"params":net.obs.parameters(),"lr":3e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler("cuda")
    output=Path(out)/f"hubert_last{layers}.json"
    result={"gpu":gpu,"layers":layers,"trainable":trainable,"seed":762,"epochs":[],"release_approved":False}
    def save():
        tmp=output.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(output)
    print("GPU_TRAIN_START",gpu,layers,trainable,flush=True)
    result["baseline_cal"]=base.evaluate(net,parts["cal"]);save()
    for ep in range(epochs):
        net.train();net.enc.eval()
        losses=[];opt.zero_grad(set_to_none=True)
        batches=np.array_split(rng.permutation(len(rows)),math.ceil(len(rows)/2))
        for j,ix in enumerate(batches):
            rr=[rows[i] for i in ix];x,mask,l=base.batch(rr);lens=net.lengths(l)
            with torch.autocast("cuda",dtype=torch.float16):
                o,_,_,_=net(x,mask)
            loss=loss_ctc(o,lens,[r[4] for r in rr])
            if not torch.isfinite(loss):raise FloatingPointError("non-finite CTC loss")
            block=min(4,len(batches)-(j//4)*4)
            scaler.scale(loss/block).backward()
            if (j+1)%4==0 or j+1==len(batches):
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))
            if (j+1)%25==0:print("GPU_STEP",gpu,layers,ep+1,j+1,len(batches),flush=True)
        metrics=base.evaluate(net,parts["cal"])
        entry={"epoch":ep+1,"loss":float(np.mean(losses)),"cal":metrics,"peak_vram_mib":round(torch.cuda.max_memory_allocated(device)/2**20)}
        result["epochs"].append(entry);save()
        print("GPU_EPOCH",json.dumps({"gpu":gpu,"layers":layers,**entry}),flush=True)
    result["development"]=base.evaluate(net,parts["dev"]);result["status"]="completed";save()
    print("GPU_RESULT",json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--cap",type=int,default=24);p.add_argument("--epochs",type=int,default=2);a=p.parse_args()
    assert torch.cuda.device_count()>=2,"Two CUDA devices required"
    assert a.cap>=8 and a.epochs>=1
    a.out.mkdir(parents=True,exist_ok=True);base.selftest()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="speechlab-gpu-") as tmp:
        root=Path(tmp);parts=base.collect(root,a.cap)
        folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision=base.PIN,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
        ctx=mp.get_context("spawn")
        jobs=[ctx.Process(target=worker,args=(gpu,layers,folder,parts,str(a.out),a.epochs)) for gpu,layers in ((0,2),(1,4))]
        for j in jobs:j.start()
        for j in jobs:j.join()
        print("GPU_EXIT_CODES",[j.exitcode for j in jobs],flush=True)
        if any(j.exitcode!=0 for j in jobs):raise SystemExit(1)
if __name__=="__main__":main()
