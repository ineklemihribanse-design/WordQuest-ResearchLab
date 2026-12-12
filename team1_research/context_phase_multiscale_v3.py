"""ContextLab V3: within-phone phase evidence + local and global sequence context.
Frozen matched HuBERT extractor. Fit-only training/normalization, cal-only policy.
Official SpeechOcean762 speaker split is reused development, not release acceptance.
"""
import argparse,collections,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from expert_vote_training_v2 import data,posterior,MODEL,REV,PHONE,PID,norm,choose,emit
from expert_vote_acceptance_audit_v1 import evaluate
from tri_expert_learning_v1 import Net,batch_order,base_loss

BASE=329
PHASE=3*137
DIM=BASE+PHASE
def phase_weights(w):
    # Split posterior mass, rather than hard timestamps, into equal-mass thirds.
    total=w.sum(1,keepdims=True)
    wn=w/np.maximum(total,1e-8)
    right=np.cumsum(wn,axis=1);left=right-wn
    parts=[]
    for j in range(3):
        a=np.maximum(0.,np.minimum(right,(j+1)/3)-np.maximum(left,j/3))
        parts.append(a/np.maximum(a.sum(1,keepdims=True),1e-8))
    return parts

def prepare(records):
    torch.set_num_threads(2)
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    vocab=json.load(open(folder+"/vocab.json"));ids={norm(k):j for k,j in vocab.items() if norm(k) in PID};assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]);blank=model.config.pad_token_id
    rng=np.random.default_rng(762)
    proj=torch.from_numpy((rng.normal(size=(model.config.hidden_size,96))/np.sqrt(model.config.hidden_size)).astype("f"))
    bank={k:[] for k in ("fit","cal","dev")};audit=collections.Counter()
    for n,((part,sp,ref,y,avg),x) in enumerate(records):
        good=np.isfinite(y).all(1);features=np.zeros((len(ref),DIM),dtype="f");valid=np.zeros(len(ref),bool)
        if x is not None:
            with torch.inference_mode():
                o=model(ex(x,sampling_rate=16000,return_tensors="pt").input_values,output_hidden_states=True)
                lp=o.logits[0].float().log_softmax(-1).numpy();w=posterior(lp,tid[ref],blank)
                if w is not None:
                    duration=w.sum(1);wn=w/np.maximum(duration[:,None],1e-8)
                    projected=[(o.hidden_states[j][0].float()@proj).numpy() for j in (4,8,12)]
                    hs=np.concatenate([wn@h for h in projected],axis=1)
                    probs=np.exp(lp);p=wn@probs
                    base=np.c_[hs,p[:,tid],p[:,blank],np.log(np.maximum(duration,.001))]
                    phases=[]
                    entropy=-(probs*lp).sum(1)
                    for a in phase_weights(w):
                        q=a@probs
                        phases.append(np.c_[a@projected[1],q[:,tid],q[:,blank],a@entropy])
                    features=np.concatenate([base]+phases,axis=1).astype("f")
                    assert features.shape==(len(ref),DIM)
                    valid=(duration>=.1)&np.isfinite(features).all(1)
                    features[~valid]=0
                else:audit[part+"_alignment_fail"]+=1
        else:audit[part+"_audio_missing"]+=1
        bank[part].append((sp,ref,y,good,features,valid))
        if (n+1)%500==0:emit("CONTEXT_V3_PROGRESS",records=n+1,total=len(records))
    assert sum(int(r[3].sum()) for rs in bank.values() for r in rs)==94445
    S={k:{r[0] for r in rs} for k,rs in bank.items()}
    assert not(S["fit"]&S["cal"] or S["fit"]&S["dev"] or S["cal"]&S["dev"])
    emit("CONTEXT_V3_BANK",slots={k:sum(int(r[3].sum()) for r in rs) for k,rs in bank.items()},covered={k:sum(int((r[3]&r[5]).sum()) for r in rs) for k,rs in bank.items()},audit=dict(audit))
    return bank

def collate(rs,mu,sd):
    B=len(rs);L=max(len(r[1]) for r in rs)
    x=torch.zeros(B,L,DIM);e=torch.zeros(B,L,dtype=torch.long);v=torch.zeros(B,L,dtype=torch.bool);g=v.clone()
    y=torch.zeros(B,L,3);length=torch.tensor([len(r[1]) for r in rs])
    for i,r in enumerate(rs):
        _,ref,yy,good,f,valid=r;n=len(ref)
        z=np.clip((f-mu)/sd,-12,12);z[~valid]=0
        x[i,:n]=torch.from_numpy(z);e[i,:n]=torch.from_numpy(ref);v[i,:n]=torch.from_numpy(valid);g[i,:n]=torch.from_numpy(good)
        y[i,:n]=torch.from_numpy(np.nan_to_num(yy))
    return x,e,v,g,y,length

class ContextV3(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.control=Net("sequence_context")
        if mode!="matched_bigru":
            self.phase=nn.Sequential(nn.Linear(137,64),nn.LayerNorm(64),nn.GELU())
            self.phase_gru=nn.GRU(64,32,batch_first=True,bidirectional=True)
            self.fuse=nn.Sequential(nn.Linear(128+64,128),nn.LayerNorm(128),nn.GELU())
        if mode=="multiscale":
            self.local=nn.Conv1d(128,128,3,padding=1,groups=8)
            self.attn=nn.MultiheadAttention(128,4,dropout=.1,batch_first=True)
            self.norm=nn.LayerNorm(128)
            self.mix=nn.Linear(256,128)
    def forward(self,x,e,valid,length):
        if self.mode=="matched_bigru":
            return self.control(x[...,:BASE],e,valid,length)[0]
        h=self.control.enc(torch.cat((x[...,:BASE],self.control.emb(e),valid.float()[...,None]),-1))
        B,L=h.shape[:2];z=self.phase(x[...,BASE:].reshape(B*L,3,137))
        z,_=self.phase_gru(z);z=z.mean(1).reshape(B,L,64)
        h=self.fuse(torch.cat((h,z),-1))
        mask=torch.arange(L,device=x.device)[None,:]>=length[:,None]
        h=h.masked_fill(mask[...,None],0.)
        seq=nn.utils.rnn.pack_padded_sequence(h,length.cpu(),batch_first=True,enforce_sorted=False)
        q,_=self.control.ctx(seq);q,_=nn.utils.rnn.pad_packed_sequence(q,batch_first=True,total_length=L)
        if self.mode=="multiscale":
            local=self.local(h.transpose(1,2)).transpose(1,2).masked_fill(mask[...,None],0.)
            # Restrict attention to +/- 6 phones, retaining distant evidence through BiGRU.
            ix=torch.arange(L,device=x.device);near=(ix[:,None]-ix[None,:]).abs()>6
            blocked=near[None,:,:].expand(B,-1,-1)&~mask[:,:,None]
            a,_=self.attn(h,h,h,key_padding_mask=mask,attn_mask=blocked.repeat_interleave(4,dim=0),need_weights=False)
            a=torch.nan_to_num(a).masked_fill(mask[...,None],0.)
            q=self.norm(q+self.mix(torch.cat((local,a),-1)))
        return self.control.vote(q)

def score(model,rs,mu,sd):
    model.eval();Y=[];Q=[];S=[];E=[]
    with torch.inference_mode():
        for ids in batch_order(rs,32,762):
            batch=[rs[i] for i in ids];x,e,v,g,y,length=collate(batch,mu,sd)
            q=model(x,e,v,length).softmax(-1)[...,0].numpy()
            for i,r in enumerate(batch):
                sp,ref,yy,good,feat,valid=r;n=len(ref)
                Y.append(yy[good]);Q.append(np.where(valid,q[i,:n],-np.inf)[good]);S.extend([sp]*int(good.sum()));E.append(ref[good])
    return np.concatenate(Y),np.concatenate(Q),np.array(S),np.concatenate(E)

def train(mode,bank,mu,sd,epochs):
    torch.manual_seed(762);model=ContextV3(mode);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    emit("CONTEXT_V3_ARM",arm=mode,parameters=sum(p.numel() for p in model.parameters()),epochs=epochs)
    for ep in range(epochs):
        model.train();total=0.;steps=slots=0
        for ids in batch_order(bank["fit"],32,762+ep):
            x,e,v,g,y,length=collate([bank["fit"][i] for i in ids],mu,sd);m=v&g
            if not m.any():continue
            z=model(x,e,v,length);L=base_loss(z[m],y[m])
            assert torch.isfinite(L);opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            total+=float(L.detach());steps+=1;slots+=int(m.sum())
        assert steps
        if ep==0 or (ep+1)%5==0 or ep+1==epochs:emit("CONTEXT_V3_EPOCH",arm=mode,epoch=ep+1,loss=total/steps,fit_slots=slots)
    cy,cq,cs,ce=score(model,bank["cal"],mu,sd);dy,dq,ds,de=score(model,bank["dev"],mu,sd)
    assert len(dy)==47369 and int((np.rint(dy[:,0]*5)>=3).sum())==1950
    strict,front=choose(cy,cq)
    r=dict(arm=mode,status="completed",strict_threshold=strict,frontier_threshold=front,release_eligible=False)
    for k,y,q,s,e in (("cal",cy,cq,cs,ce),("dev",dy,dq,ds,de)):
        for pol,t in (("strict",strict),("frontier",front)):r[k+"_"+pol]=evaluate(y,q,s,e,t,bootstrap=500)
    emit("CONTEXT_V3_RESULT",arm=mode,dev_frontier=r["dev_frontier"]["total"],dev_strict=r["dev_strict"]["total"],cal_frontier=r["cal_frontier"]["total"],intervals=r["dev_frontier"]["cluster_intervals"],release_eligible=False)
    return r

def smoke():
    w=np.array([[.1,.2,.3,.4],[0,0,0,1],[0,0,0,0]],dtype="f");a=phase_weights(w)
    assert all(np.allclose(z[:2].sum(1),1,atol=1e-6) for z in a)
    assert np.allclose(sum(a)/3,w,atol=1e-6)
    def row(n):
        return ("speaker",np.arange(n)%39,np.tile(np.array([[.6,.2,.2]],dtype="f"),(n,1)),np.ones(n,bool),np.ones((n,DIM),dtype="f"),np.ones(n,bool))
    mu=np.zeros(DIM,dtype="f");sd=np.ones(DIM,dtype="f")
    for mode in ("matched_bigru","phase_bigru","multiscale"):
        model=ContextV3(mode);x,e,v,g,y,length=collate([row(2),row(12)],mu,sd)
        z=model(x,e,v,length);assert z.shape==(2,12,3) and torch.isfinite(z).all()
        L=base_loss(z[g&v],y[g&v]);L.backward();assert torch.isfinite(L) and model.control.ctx.weight_ih_l0.grad is not None
        if mode!="matched_bigru":assert model.phase_gru.weight_ih_l0.grad is not None
        if mode=="multiscale":assert model.attn.in_proj_weight.grad is not None
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        model.eval()
        with torch.inference_mode():
            z1=model(x,e,v,length)[0,:2]
            x2,e2,v2,g2,y2,l2=collate([row(2)],mu,sd)
            z2=model(x2,e2,v2,l2)[0]
            assert torch.allclose(z1,z2,atol=1e-5)
    emit("CONTEXT_V3_SMOKE",passed=True,arms=3,checks="phase mass conservation, gradient, padded sequence invariance")

def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--epochs",type=int,default=20);a=p.parse_args()
    torch.set_num_threads(2);smoke();a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    bank=prepare(data(a.work));fit=np.concatenate([r[4][r[3]&r[5]] for r in bank["fit"]]);mu=fit.mean(0);sd=np.maximum(fit.std(0),1e-5);del fit
    reports=[]
    for mode in ("matched_bigru","phase_bigru","multiscale"):
        reports.append(train(mode,bank,mu,sd,a.epochs))
        (a.out/"context_v3_summary.json").write_text(json.dumps(dict(reports=reports,status="completed" if len(reports)==3 else "partial",release_eligible=False,scope="reused development; human majority error detection; no exact edit identity, device or independent acceptance"),allow_nan=False))
    emit("CONTEXT_V3_TERMINAL",arms=len(reports),release_eligible=False)
if __name__=="__main__":main()
