"""Focused ContextLab follow-up: matched control vs majority head and global
hard-negative ranking. Full SLR101, no test tuning. Research-only.
One shared extraction; new candidates are not release approvals.
"""
import argparse,math,json,collections
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tri_expert_learning_v1 import prepare,collate,batch_order,base_loss,consensus_loss,Net
from expert_vote_training_v2 import data,choose,emit
from expert_vote_acceptance_audit_v1 import evaluate

class ContextModel(Net):
    def __init__(self,arm):
        super().__init__("sequence_context")
        self.mode=arm
        if arm!="context_control":self.count=nn.Linear(128,6)

def majority_logit(v,c,mode):
    if mode=="context_control":return v[...,0]-torch.logsumexp(v[...,1:],-1)
    return torch.logsumexp(c[...,3:],-1)-torch.logsumexp(c[...,:3],-1)

def grouped_loss(v,c,y,mode,negative=None):
    L=base_loss(v,y)
    if mode!="context_control":
        L=L+consensus_loss(c,y)
    if mode=="context_global_rank" and negative is not None and len(negative):
        score=majority_logit(v,c,mode)
        bad=torch.round(y[:,0]*5)
        pos=score[bad>=3]
        if len(pos):L=L+.5*F.softplus(.5+negative[None,:]-pos[:,None]).mean()
        L=L+.25*F.softplus(negative).mean()
    return L

def make_pool(model,rs,mu,sd):
    # Mine only fit negatives, separately protecting human-accepted accents.
    model.eval();candidates={"clean":[],"accent":[],"disputed":[]}
    with torch.inference_mode():
        for ids in batch_order(rs,32,762):
            x,e,v,g,y,_,length=collate([rs[i] for i in ids],mu,sd)
            p,c=model(x,e,v,length);score=majority_logit(p,c,model.mode)
            m=v&g;bad=torch.round(y[...,0]*5)
            for name,mask in (("clean",m&(bad==0)),("accent",m&(bad==0)&(y[...,1]>0)),("disputed",m&(bad>0)&(bad<3))):
                for j,k in torch.nonzero(mask,as_tuple=False).tolist():
                    candidates[name].append((float(score[j,k]),ids[j],k))
    pool={}
    for name,z in candidates.items():
        n=min(len(z),max(16,math.ceil(.01*len(z))))
        pool[name]=sorted(z,reverse=True)[:n]
    model.train();return pool

def hard_scores(model,rs,mu,sd,pool,rng):
    selected=[]
    for name,n in (("clean",32),("accent",16),("disputed",16)):
        z=pool[name]
        if z:
            ii=rng.choice(len(z),size=min(n,len(z)),replace=False)
            selected.extend((z[j][1],z[j][2]) for j in ii)
    if not selected:return None
    ids=list(dict.fromkeys(i for i,k in selected));idx={i:j for j,i in enumerate(ids)}
    x,e,v,g,y,_,length=collate([rs[i] for i in ids],mu,sd)
    p,c=model(x,e,v,length);s=majority_logit(p,c,model.mode)
    return torch.stack([s[idx[i],k] for i,k in selected])

def score(model,rs,mu,sd):
    model.eval();Y=[];Q=[];S=[];E=[]
    with torch.inference_mode():
        for ids in batch_order(rs,32,762):
            batch=[rs[i] for i in ids];x,e,v,g,y,_,length=collate(batch,mu,sd)
            p,c=model(x,e,v,length);q=majority_logit(p,c,model.mode).sigmoid().numpy()
            for i,r in enumerate(batch):
                sp,ref,yy,good,f,valid=r;n=len(ref)
                Y.append(yy[good]);Q.append(np.where(valid,q[i,:n],-np.inf)[good]);S.extend([sp]*int(good.sum()));E.append(ref[good])
    return np.concatenate(Y),np.concatenate(Q),np.array(S),np.concatenate(E)

def train_arm(mode,bank,mu,sd,epochs):
    torch.manual_seed(762);model=ContextModel(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02);rng=np.random.default_rng(762)
    for ep in range(epochs):
        pool=make_pool(model,bank["fit"],mu,sd) if mode=="context_global_rank" else None
        model.train();steps=slots=0;total=0.
        for ids in batch_order(bank["fit"],32,762+ep):
            x,e,v,g,y,_,length=collate([bank["fit"][i] for i in ids],mu,sd);m=v&g
            if not m.any():continue
            p,c=model(x,e,v,length)
            negative=hard_scores(model,bank["fit"],mu,sd,pool,rng) if pool else None
            L=grouped_loss(p[m],c[m] if c is not None else None,y[m],mode,negative)
            assert torch.isfinite(L);opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            total+=float(L.detach());steps+=1;slots+=int(m.sum())
        assert steps>0
        if ep==0 or (ep+1)%5==0 or ep+1==epochs:emit("CONTEXT_V2_EPOCH",arm=mode,epoch=ep+1,loss=total/steps,fit_slots=slots,hard_pool={k:len(z) for k,z in pool.items()} if pool else {})
    cy,cq,cs,ce=score(model,bank["cal"],mu,sd);dy,dq,ds,de=score(model,bank["dev"],mu,sd)
    assert len(dy)==47369 and int((np.rint(dy[:,0]*5)>=3).sum())==1950
    strict,front=choose(cy,cq)
    r=dict(arm=mode,strict_threshold=strict,frontier_threshold=front,status="completed",release_eligible=False)
    for k,y,q,s,e in (("cal",cy,cq,cs,ce),("dev",dy,dq,ds,de)):
        for pol,t in (("strict",strict),("frontier",front)):r[k+"_"+pol]=evaluate(y,q,s,e,t,bootstrap=500)
    emit("CONTEXT_V2_RESULT",arm=mode,dev_frontier=r["dev_frontier"]["total"],dev_strict=r["dev_strict"]["total"],cal_frontier=r["cal_frontier"]["total"],intervals=r["dev_frontier"]["cluster_intervals"],release_eligible=False)
    return r

def smoke():
    rs=[("s",np.array([1,2,3]),np.array([[0,0,1],[.6,.2,.2],[0,1.,0]],dtype="f"),np.ones(3,bool),np.ones((3,329),dtype="f"),np.ones(3,bool))]
    mu=np.zeros(329,dtype="f");sd=np.ones(329,dtype="f")
    for mode in ("context_control","context_consensus","context_global_rank"):
        m=ContextModel(mode);x,e,v,g,y,_,length=collate(rs,mu,sd);p,c=m(x,e,v,length)
        pool=make_pool(m,rs,mu,sd) if mode=="context_global_rank" else None
        neg=hard_scores(m,rs,mu,sd,pool,np.random.default_rng(762)) if pool else None
        L=grouped_loss(p[g],c[g] if c is not None else None,y[g],mode,neg)
        L.backward();assert torch.isfinite(L) and m.ctx.weight_ih_l0.grad is not None
    emit("CONTEXT_V2_SMOKE",passed=True,arms=3)

def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--epochs",type=int,default=20);a=p.parse_args()
    torch.set_num_threads(2);smoke();a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    bank=prepare(data(a.work));fit=np.concatenate([r[4][r[3]&r[5]] for r in bank["fit"]]);mu=fit.mean(0);sd=np.maximum(fit.std(0),1e-5);del fit
    reports=[]
    for mode in ("context_control","context_consensus","context_global_rank"):
        reports.append(train_arm(mode,bank,mu,sd,a.epochs))
        (a.out/"context_v2_summary.json").write_text(json.dumps(dict(reports=reports,status="completed" if len(reports)==3 else "partial",release_eligible=False,scope="matched contextual heads on full official reused speaker split; no independent acceptance or exact edit identity"),allow_nan=False))
    emit("CONTEXT_V2_TERMINAL",arms=len(reports),release_eligible=False)
if __name__=="__main__":main()
