"""Dense temporal transport and privileged prompt distillation research.
Inspired by CROTTC/IF; NOT the paper's exact implementation or weights.
Fully annotated known utterances, frozen acoustic backbone; held inference
never sees prompt until edit alignment for evaluation. Aggregate only.
"""
import argparse,collections,json,tempfile,math,re,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from huggingface_hub import HfApi,snapshot_download
import sequence_multitask_ctc as base
from kaggle_per_frame_v1 import update,report
def emit(tag,**kw):print(tag,json.dumps(kw,allow_nan=False),flush=True)
def transport(logits,ids,eps=.25):
    # Entropic temporal OT proxy: acoustic cost + relative monotonic position
    # penalty; uniform row and column masses. Dense nonblank targets, not CTC.
    # The band is soft: this is NOT strict-monotonic OTTC reproduction.
    T,K=logits.shape[0],len(ids)
    t=(torch.arange(T,device=logits.device)+.5)/T
    u=(torch.arange(K,device=logits.device)+.5)/K
    lp=logits.detach().log_softmax(-1)
    cost=-lp[:,ids]+6*(t[:,None]-u[None,:]).abs()
    logk=-cost/eps
    loga=torch.full((T,),-math.log(T),device=logits.device)
    logb=torch.full((K,),-math.log(K),device=logits.device)
    v=torch.zeros_like(logb)
    for _ in range(24):
        r=loga-torch.logsumexp(logk+v[None,:],1)
        v=logb-torch.logsumexp(logk+r[:,None],0)
    mass=(logk+r[:,None]+v[None,:]).softmax(1)
    target=torch.zeros_like(logits);target.scatter_add_(1,ids[None,:].expand(T,K),mass)
    assert torch.isfinite(target).all()
    return target
class Head(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(d,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.12),nn.Linear(192,96),nn.GELU())
        self.ctc=nn.Linear(96,40);self.dense=nn.Linear(96,40)
        self.emb=nn.Embedding(40,48)
        self.teacher=nn.Sequential(nn.Linear(144,96),nn.GELU(),nn.Linear(96,96),nn.GELU())
        self.teacher_out=nn.Linear(96,40)
    def forward(self,x,ref=None):
        h=self.enc(x);o=self.ctc(h);z=self.dense(h)
        if ref is None:return o,z,h,None,None
        ix=(torch.arange(len(x),device=x.device)*len(ref)//len(x)).clamp(max=len(ref)-1)
        th=self.teacher(torch.cat((h.detach(),self.emb(ref[ix])),1))
        return o,z,h,self.teacher_out(th),th
def get_frames(parts,device):
    repo="facebook/hubert-large-ls960-ft";info=HfApi(token=False).model_info(repo,files_metadata=True)
    license=info.card_data.to_dict().get("license")
    assert license in ("apache-2.0","mit") and not info.private and not info.gated
    folder=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
    emit("DIRECT_SOURCE",encoder=repo,revision=info.sha,license=license)
    net=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=Path(folder,"model.safetensors").exists(),weights_only=True,attn_implementation="eager").to(device).eval()
    bank={}
    with torch.inference_mode():
        for key,rows in parts.items():
            out=[]
            for j,r in enumerate(rows):
                x=torch.from_numpy(r[2])[None,:].to(device)
                h=net(x,output_hidden_states=True).hidden_states
                z=torch.cat([h[len(h)*2//3][0],h[-1][0]],1).cpu().numpy().astype(np.float16)
                assert np.isfinite(z).all() and len(z)>=len(r[4])+sum(a==b for a,b in zip(r[4],r[4][1:]))
                out.append((r,z))
                if j%100==0:emit("DIRECT_FEATURES",encoder=repo,part=key,clips=j,total=len(rows))
            bank[key]=out
    del net;torch.cuda.empty_cache()
    return bank
def ctc(o,ids):
    T=len(o);return F.ctc_loss(o.log_softmax(-1)[:,None,:],ids,torch.tensor([T]),torch.tensor([len(ids)]),blank=0,reduction="mean",zero_infinity=False)
def train(bank,mode,gpu,epochs=3):
    dev=f"cuda:{gpu}";torch.cuda.set_device(gpu);torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Head(bank["fit"][0][1].shape[1]).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    fit=bank["fit"]
    for ep in range(epochs):
        net.train();losses=[]
        for ids in np.array_split(rng.permutation(len(fit)),math.ceil(len(fit)/8)):
            opt.zero_grad();loss=0.
            for j in ids:
                r,z=fit[j];x=torch.from_numpy(z.astype("f")).to(dev);obs=torch.tensor(r[4],device=dev);ref=torch.tensor(r[3],device=dev)
                use_if=mode in ("if_logits","if_features","ot_if")
                o,d,h,to,th=net(x,ref if use_if else None)
                L=ctc(o,obs)
                if mode in ("ot","ot_consistency","ot_if"):
                    target=transport(d,obs)
                    L=L+.3*-(target*d.log_softmax(-1)).sum(1).mean()
                if mode in ("consistency","ot_consistency","ot_if"):
                    noisy=x+torch.randn_like(x)*.035
                    q,dd,_,_,_=net(noisy)
                    L=L+.15*F.kl_div(q.log_softmax(-1),o.detach().softmax(-1),reduction="batchmean")
                    if mode!="consistency":L=L+.1*F.kl_div(dd.log_softmax(-1),d.detach().softmax(-1),reduction="batchmean")
                if use_if:
                    # Teacher receives canonical reference at training only;
                    # acoustic student's inference path is prompt-free.
                    L=L+.4*ctc(to,obs)+.2*F.kl_div((o/2).log_softmax(-1),(to.detach()/2).softmax(-1),reduction="batchmean")*4
                    if mode in ("if_features","ot_if"):L=L+.15*F.mse_loss(h,th.detach())
                assert torch.isfinite(L);loss=loss+L/len(ids)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();losses.append(float(loss.detach()))
        emit("DIRECT_EPOCH",mode=mode,epoch=ep+1,loss=float(np.mean(losses)),fit_clips=len(fit))
    net.eval();result={}
    for key in ("cal","dev"):
        cnt=collections.Counter()
        with torch.inference_mode():
            for r,z in bank[key]:
                o,_,_,_,_=net(torch.from_numpy(z.astype("f")).to(dev))
                hyp=base.greedy(o.cpu());update(cnt,r,hyp)
        result[key]=report(cnt)
    return dict(arm=mode,**result,release_approved=False,scope="raw greedy sequence metrics; no low-FAR release calibration; same held speakers")
def selftest():
    q=torch.zeros(16,40,requires_grad=True);t=transport(q,torch.tensor([1,2,1,3]))
    assert t.shape==q.shape and torch.allclose(t.sum(1),torch.ones(16),atol=1e-5)
    assert torch.all(t[:,0]==0) and torch.isfinite(-(t*q.log_softmax(-1)).sum())
    m=Head(8);x=torch.zeros(16,8);o,d,h,a,b=m(x)
    assert o.shape==(16,40) and a is None and b is None
    base.selftest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--selftest",action="store_true");p.add_argument("--cap",type=int,default=36);a=p.parse_args()
    selftest()
    if a.selftest:return
    assert torch.cuda.device_count()==2 and tuple(map(int,torch.__version__.split("+")[0].split(".")[:2]))>=(2,6)
    torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as w:
        emit("DIRECT_STAGE",stage="collect")
        parts=base.collect(Path(w),a.cap)
        emit("DIRECT_STAGE",stage="frozen_frames")
        bank=get_frames(parts,"cuda:0")
        reports=[]
        for j,mode in enumerate(("ctc","ot","consistency","ot_consistency","if_logits","if_features","ot_if")):
            emit("DIRECT_STAGE",stage="fit_"+mode)
            r=train(bank,mode,j%2);reports.append(r);emit("DIRECT_RESULT",**r)
            (a.out/"direct_summary.json").write_text(json.dumps(dict(status="partial",reports=reports,release_approved=False),allow_nan=False))
        (a.out/"direct_summary.json").write_text(json.dumps(dict(status="completed",reports=reports,release_approved=False),allow_nan=False))
if __name__=="__main__":
    try:main()
    except Exception as e:
        emit("DIRECT_SAFE_ERROR",error_type=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,func=f.name) for f in traceback.extract_tb(e.__traceback__)[-5:]])
        raise SystemExit(1)
