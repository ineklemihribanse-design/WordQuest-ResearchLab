"""Three complementary expert-vote experiments sharing one frozen feature pass.
Sequence context, explicit human consensus/uncertainty, phonological counterfactual
contrast. All train on fit speakers only; official test is reused development.
No audio, rows, features, weights or speaker IDs exported.
"""
import argparse,collections,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from expert_vote_training_v2 import data,posterior,MODEL,REV,PHONE,PID,norm,choose,emit
from expert_vote_acceptance_audit_v1 import evaluate
# Broad sound families are training priors, not expert observations.
GROUPS=["AA AE AH AO EH ER IH IY UH UW","AW AY EY OW OY","P B T D K G","F V TH DH S Z SH ZH HH","CH JH","M N NG","L R W Y"]
FAMILY={PID[p]:i for i,g in enumerate(GROUPS) for p in g.split()}
assert set(FAMILY)==set(range(39))
def prepare(records):
    torch.set_num_threads(2)
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    v=json.load(open(folder+"/vocab.json"));ids={norm(k):j for k,j in v.items() if norm(k) in PID};assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]);blank=model.config.pad_token_id
    rng=np.random.default_rng(762)
    proj=torch.from_numpy((rng.normal(size=(model.config.hidden_size,96))/np.sqrt(model.config.hidden_size)).astype("f"))
    bank={k:[] for k in ("fit","cal","dev")};audit=collections.Counter()
    for n,((part,sp,ref,y,avg),x) in enumerate(records):
        good=np.isfinite(y).all(1);features=np.zeros((len(ref),329),dtype="f");valid=np.zeros(len(ref),bool)
        if x is not None:
            with torch.inference_mode():
                o=model(ex(x,sampling_rate=16000,return_tensors="pt").input_values,output_hidden_states=True)
                lp=o.logits[0].float().log_softmax(-1).numpy();w=posterior(lp,tid[ref],blank)
                if w is not None:
                    duration=w.sum(1);wn=w/np.maximum(duration[:,None],1e-8)
                    hs=torch.cat([torch.from_numpy(wn)@(o.hidden_states[j][0].float()@proj) for j in (4,8,12)],1).numpy()
                    prob=wn@np.exp(lp)
                    features=np.c_[hs,prob[:,tid],prob[:,blank],np.log(np.maximum(duration,.001))].astype("f")
                    valid=(duration>=.1)&np.isfinite(features).all(1)
                    features[~valid]=0
                else:audit[part+"_alignment_fail"]+=1
        else:audit[part+"_audio_missing"]+=1
        bank[part].append((sp,ref,y,good,features,valid))
        if (n+1)%500==0:emit("TRI_EXPERT_PROGRESS",records=n+1,total=len(records))
    assert sum(int(r[3].sum()) for rs in bank.values() for r in rs)==94445
    S={k:{r[0] for r in rs} for k,rs in bank.items()}
    assert not(S["fit"]&S["cal"] or S["fit"]&S["dev"] or S["cal"]&S["dev"])
    emit("TRI_EXPERT_BANK",slots={k:sum(int(r[3].sum()) for r in rs) for k,rs in bank.items()},covered={k:sum(int((r[3]&r[5]).sum()) for r in rs) for k,rs in bank.items()},audit=dict(audit))
    return bank
class Net(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.emb=nn.Embedding(39,32)
        self.enc=nn.Sequential(nn.Linear(329+32+1,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.15),nn.Linear(192,128),nn.GELU())
        self.ctx=nn.GRU(128,64,batch_first=True,bidirectional=True) if arm=="sequence_context" else None
        self.vote=nn.Linear(128,3)
        self.count=nn.Linear(128,6) if arm=="human_consensus" else None
    def forward(self,x,e,valid,length):
        h=self.enc(torch.cat((x,self.emb(e),valid.float()[...,None]),-1))
        if self.ctx is not None:
            seq=nn.utils.rnn.pack_padded_sequence(h,length.cpu(),batch_first=True,enforce_sorted=False)
            z,_=self.ctx(seq);h,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])
        return self.vote(h),self.count(h) if self.count is not None else None
def collate(rs,mu,sd):
    B=len(rs);L=max(len(r[1]) for r in rs)
    x=torch.zeros(B,L,329);e=torch.zeros(B,L,dtype=torch.long);v=torch.zeros(B,L,dtype=torch.bool);g=v.clone()
    y=torch.zeros(B,L,3);raw=torch.zeros(B,L,39);length=torch.tensor([len(r[1]) for r in rs])
    for i,r in enumerate(rs):
        _,ref,yy,good,f,valid=r;n=len(ref)
        z=np.clip((f-mu)/sd,-12,12);z[~valid]=0
        x[i,:n]=torch.from_numpy(z);e[i,:n]=torch.from_numpy(ref);v[i,:n]=torch.from_numpy(valid);g[i,:n]=torch.from_numpy(good)
        y[i,:n]=torch.from_numpy(np.nan_to_num(yy));raw[i,:n]=torch.from_numpy(f[:,288:327])
    return x,e,v,g,y,raw,length
def batch_order(rs,batch,seed):
    ids=sorted(range(len(rs)),key=lambda i:len(rs[i][1]))
    groups=[ids[i:i+batch] for i in range(0,len(ids),batch)];random.Random(seed).shuffle(groups)
    return groups
def base_loss(logits,y):
    z=logits.float();ce=-(y*z.log_softmax(-1)).sum(-1)
    p=z.softmax(-1)[:,0];clean=y[:,0]==0;err=torch.round(y[:,0]*5)>=3
    loss=(ce*(1+3*y[:,0]+.8*y[:,1])).mean()
    if clean.any():
        hard=p[clean].topk(max(1,int(clean.sum().item()*.05))).values
        loss=loss+.5*hard.mean()
        if err.any():loss=loss+.3*F.softplus(hard[None,:]-p[err][:,None]+.2).mean()
    return loss
def consensus_loss(count,y):
    k=torch.round(y[:,0]*5).long();p=count.softmax(-1)
    major=(k>=3).float();uncertain=((k>0)&(k<5)).float()
    return F.cross_entropy(count,k,reduction="none").mul(1+3*major).mean()+F.binary_cross_entropy(p[:,3:].sum(-1).clamp(1e-6,1-1e-6),major)+.3*F.binary_cross_entropy(p[:,1:5].sum(-1).clamp(1e-6,1-1e-6),uncertain)
def swap_expected(e,raw,eligible):
    # Same broad family, strongest acoustic rival; actual audio unchanged.
    # These are synthetic reference mismatches, NOT observed learner errors.
    e2=e.clone();indices=torch.nonzero(eligible,as_tuple=False)
    for i,j in indices.tolist():
        p=int(e[i,j]);c=[k for k in range(39) if k!=p and FAMILY[k]==FAMILY[p]]
        if not c:continue
        e2[i,j]=max(c,key=lambda k:(float(raw[i,j,k]),-k))
    return e2,eligible&(e2!=e)
def probability(arm,v,c):
    return c.softmax(-1)[...,3:].sum(-1) if arm=="human_consensus" else v.softmax(-1)[...,0]
def evaluate_part(model,rs,mu,sd):
    model.eval();Y=[];Q=[];S=[];E=[]
    with torch.inference_mode():
        for ids in batch_order(rs,32,762):
            batch=[rs[i] for i in ids];x,e,v,g,y,raw,length=collate(batch,mu,sd)
            p,c=model(x,e,v,length);q=probability(model.arm,p,c).numpy()
            for i,r in enumerate(batch):
                _,ref,yy,good,f,valid=r;n=len(ref);z=np.where(valid,q[i,:n],-np.inf)
                Y.append(yy[good]);Q.append(z[good]);S.extend([r[0]]*int(good.sum()));E.append(ref[good])
    return np.concatenate(Y),np.concatenate(Q),np.array(S),np.concatenate(E)
def train_arm(arm,bank,mu,sd,epochs):
    torch.manual_seed(762);model=Net(arm);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    emit("TRI_EXPERT_ARM",arm=arm,epochs=epochs,parameters=sum(p.numel() for p in model.parameters()))
    for ep in range(epochs):
        model.train();total=0.;steps=slots=swapped=0
        for ids in batch_order(bank["fit"],32,762+ep):
            rs=[bank["fit"][i] for i in ids];x,e,v,g,y,raw,length=collate(rs,mu,sd);m=v&g
            if not m.any():continue
            z,c=model(x,e,v,length);L=base_loss(z[m],y[m])
            if arm=="human_consensus":L=L+consensus_loss(c[m],y[m])
            if arm=="phonological_contrast":
                eligible=m&(y[...,2]==1)
                e2,sw=swap_expected(e,raw,eligible)
                if sw.any():
                    z2,_=model(x,e2,v,length)
                    # Counterfactual reference only, auxiliary ranking loss.
                    positive=z[sw].log_softmax(-1)[:,0];negative=z2[sw].log_softmax(-1)[:,0]
                    L=L+.25*F.softplus(.5+positive-negative).mean();swapped+=int(sw.sum())
            assert torch.isfinite(L);opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            total+=float(L.detach());steps+=1;slots+=int(m.sum())
        assert steps and (arm!="phonological_contrast" or swapped>0)
        if ep==0 or (ep+1)%5==0 or ep+1==epochs:emit("TRI_EXPERT_EPOCH",arm=arm,epoch=ep+1,loss=total/steps,fit_slots=slots,synthetic_reference_swaps=swapped)
    cy,cq,cs,ce=evaluate_part(model,bank["cal"],mu,sd);dy,dq,ds,de=evaluate_part(model,bank["dev"],mu,sd)
    strict,front=choose(cy,cq);r=dict(arm=arm,status="completed",strict_threshold=strict,frontier_threshold=front,release_eligible=False)
    for k,y,q,s,e in (("cal",cy,cq,cs,ce),("dev",dy,dq,ds,de)):
        for pol,t in (("strict",strict),("frontier",front)):
            r[k+"_"+pol]=evaluate(y,q,s,e,t,bootstrap=500)
    emit("TRI_EXPERT_RESULT",arm=arm,cal_frontier=r["cal_frontier"]["total"],dev_frontier=r["dev_frontier"]["total"],dev_strict=r["dev_strict"]["total"],intervals=r["dev_frontier"]["cluster_intervals"],release_eligible=False)
    return r
def smoke():
    rs=[("s",np.array([PID["IH"],PID["T"]]),np.array([[0,0,1],[.6,.2,.2]],dtype="f"),np.ones(2,bool),np.ones((2,329),dtype="f"),np.ones(2,bool))]
    x,e,v,g,y,raw,length=collate(rs,np.zeros(329,dtype="f"),np.ones(329,dtype="f"))
    e2,sw=swap_expected(e,raw,g&(y[...,2]==1))
    assert sw.sum()==1 and e2[0,0]!=e[0,0] and e2[0,1]==e[0,1]
    for arm in ("control","sequence_context","human_consensus","phonological_contrast"):
        net=Net(arm);z,c=net(x,e,v,length);L=base_loss(z[g],y[g])
        if c is not None:L=L+consensus_loss(c[g],y[g])
        L.backward();assert torch.isfinite(L) and any(p.grad is not None for p in net.parameters())
        assert probability(arm,z,c).shape==(1,2)
    emit("TRI_EXPERT_SMOKE",passed=True,arms=4)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--epochs",type=int,default=20);a=p.parse_args()
    torch.set_num_threads(2);smoke();a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    bank=prepare(data(a.work));fit=np.concatenate([r[4][r[5]&r[3]] for r in bank["fit"]]);mu=fit.mean(0);sd=np.maximum(fit.std(0),1e-5);del fit
    reports=[]
    for arm in ("control","sequence_context","human_consensus","phonological_contrast"):
        reports.append(train_arm(arm,bank,mu,sd,a.epochs))
        (a.out/"tri_expert_summary.json").write_text(json.dumps(dict(reports=reports,status="completed" if len(reports)==4 else "partial",release_eligible=False,scope="shared frozen HuBERT features, reused official dev, majority error detection only; synthetic reference swap not a real edit label"),allow_nan=False))
    emit("TRI_EXPERT_TERMINAL",arms=len(reports),release_eligible=False)
if __name__=="__main__":main()
