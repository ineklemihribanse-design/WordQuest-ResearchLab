"""ContextLab V4: isolate acoustic context from prompt context.
Same full official human-vote corpus, fixed reference-conditioned CTC alignment.
Not prompt-free; prompt-only control is a leakage/shortcut diagnostic, not a product.
No audio, raw scores, speaker IDs or weights exported.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tri_expert_learning_v1 import prepare,collate,batch_order,base_loss,Net
from expert_vote_training_v2 import data,choose,emit
from expert_vote_acceptance_audit_v1 import evaluate

class AcousticContext(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        if mode=="matched_control":
            self.control=Net("sequence_context")
        else:
            self.embedding=nn.Embedding(39,32)
            self.acoustic=nn.Sequential(nn.Linear(330,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15))
            d=32 if mode=="prompt_only" else 128
            self.context=nn.GRU(d,64,batch_first=True,bidirectional=True)
            self.head=nn.Sequential(nn.Linear(160 if mode=="prompt_only" else 288,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,3))
    def forward(self,x,e,v,length):
        if self.mode=="matched_control":return self.control(x,e,v,length)[0]
        expected=self.embedding(e)
        h=None if self.mode=="prompt_only" else self.acoustic(torch.cat((x,v.float()[...,None]),-1))
        seq=expected if h is None else h
        packed=nn.utils.rnn.pack_padded_sequence(seq,length.cpu(),batch_first=True,enforce_sorted=False)
        z,_=self.context(packed)
        z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])
        return self.head(torch.cat((z,expected) if h is None else (z,h,expected),-1))

def scores(model,rs,mu,sd):
    model.eval();Y=[];Q=[];S=[];E=[]
    with torch.inference_mode():
        for ids in batch_order(rs,32,762):
            batch=[rs[i] for i in ids];x,e,v,g,y,raw,length=collate(batch,mu,sd)
            q=model(x,e,v,length).softmax(-1)[...,0].numpy()
            for i,r in enumerate(batch):
                sp,ref,yy,good,feat,valid=r;n=len(ref)
                Y.append(yy[good]);Q.append(np.where(valid,q[i,:n],-np.inf)[good]);S.extend([sp]*int(good.sum()));E.append(ref[good])
    return np.concatenate(Y),np.concatenate(Q),np.array(S),np.concatenate(E)

def train(mode,bank,mu,sd,epochs):
    torch.manual_seed(762);model=AcousticContext(mode);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    for ep in range(epochs):
        model.train();total=0.;steps=slots=0
        for ids in batch_order(bank["fit"],32,762+ep):
            x,e,v,g,y,raw,length=collate([bank["fit"][i] for i in ids],mu,sd);m=v&g
            if not m.any():continue
            z=model(x,e,v,length);loss=base_loss(z[m],y[m])
            assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            steps+=1;slots+=int(m.sum());total+=float(loss.detach())
        assert steps
        if ep==0 or (ep+1)%5==0 or ep+1==epochs:emit("CONTEXT_V4_EPOCH",arm=mode,epoch=ep+1,loss=total/steps,fit_slots=slots)
    cy,cq,cs,ce=scores(model,bank["cal"],mu,sd);dy,dq,ds,de=scores(model,bank["dev"],mu,sd)
    assert len(dy)==47369 and int((np.rint(dy[:,0]*5)>=3).sum())==1950
    strict,front=choose(cy,cq)
    r=dict(arm=mode,strict_threshold=strict,frontier_threshold=front,release_eligible=False)
    for k,y,q,s,e in (("cal",cy,cq,cs,ce),("dev",dy,dq,ds,de)):
        for pol,t in (("strict",strict),("frontier",front)):r[k+"_"+pol]=evaluate(y,q,s,e,t,bootstrap=500)
    emit("CONTEXT_V4_RESULT",arm=mode,cal_frontier=r["cal_frontier"]["total"],dev_frontier=r["dev_frontier"]["total"],dev_strict=r["dev_strict"]["total"],intervals=r["dev_frontier"]["cluster_intervals"],release_eligible=False)
    return r

def smoke():
    def row(n):
        return ("s",np.arange(n)%39,np.tile(np.array([[.6,.2,.2]],dtype="f"),(n,1)),np.ones(n,bool),np.ones((n,329),dtype="f"),np.ones(n,bool))
    x,e,v,g,y,raw,l=collate([row(2),row(7)],np.zeros(329,dtype="f"),np.ones(329,dtype="f"))
    for mode in ("matched_control","prompt_only","acoustic_context"):
        m=AcousticContext(mode)
        z=m(x,e,v,l);loss=base_loss(z[g],y[g]);loss.backward()
        assert z.shape==(2,7,3) and torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        m.eval()
        with torch.inference_mode():
            q=m(x,e,v,l);q2=m(x+torch.randn_like(x),e,v,l)
            if mode=="prompt_only":assert torch.equal(q,q2)
            else:assert not torch.allclose(q[g],q2[g])
            # A shorter utterance must be invariant to padded neighbors.
            q3=m(x[:1,:2],e[:1,:2],v[:1,:2],l[:1])
            assert torch.allclose(q[0,:2],q3[0],atol=1e-5)
    emit("CONTEXT_V4_SMOKE",passed=True,checks="gradient, acoustic intervention, padding invariance")
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--epochs",type=int,default=20);a=p.parse_args()
    torch.set_num_threads(2);smoke();a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    bank=prepare(data(a.work));fit=np.concatenate([r[4][r[3]&r[5]] for r in bank["fit"]]);mu=fit.mean(0);sd=np.maximum(fit.std(0),1e-5);del fit
    reports=[]
    for mode in ("matched_control","prompt_only","acoustic_context"):
        reports.append(train(mode,bank,mu,sd,a.epochs))
        (a.out/"context_v4_summary.json").write_text(json.dumps(dict(reports=reports,status="completed" if len(reports)==3 else "partial",release_eligible=False,scope="same reused official dev; prompt-only diagnostic control not release candidate; forced CTC alignment remains; majority error detection, not exact identity"),allow_nan=False))
    emit("CONTEXT_V4_TERMINAL",arms=len(reports),release_eligible=False)
if __name__=="__main__":main()
