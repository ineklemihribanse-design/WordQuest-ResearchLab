"""Controlled late-layer objective ablation on existing learner partitions.
No new test cohort, no public checkpoints. L2-ARCTIC NC research only.
"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from huggingface_hub import snapshot_download
from targeted_encoder_adaptation import Net,collect,PIN,ATTR,L,scores,report
class ContrastNet(Net):
    def __init__(self,folder):
        super().__init__(folder,"last2")
        d=self.obs.in_features
        self.projection=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,64))
    def forward(self,x,half,e):
        h=self.enc(x).last_hidden_state
        t=(torch.arange(h.shape[1],device=x.device)*self.stride+(self.rec-1)/2)/16000
        delta=(t-L/32000).abs();mask=delta[None,:]<=half[:,None];mask[:,int(delta.argmin())]=True
        z=(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
        return self.obs(z),self.err(torch.cat([z,F.one_hot(e,39).float()],1)).squeeze(1),self.attr(z),F.normalize(self.projection(z),dim=1)
def supcon(z,y):
    sim=z@z.T/.12
    eye=torch.eye(len(y),dtype=torch.bool,device=y.device)
    same=(y[:,None]==y[None,:])&~eye
    count=same.sum(1)
    logp=sim-torch.logsumexp(sim.masked_fill(eye,-torch.inf),dim=1,keepdim=True)
    loss=-(torch.where(same,logp,0).sum(1)/count.clamp_min(1))
    return loss[count>0].mean() if (count>0).any() else z.sum()*0
def selftest():
    z=F.normalize(torch.randn(8,4,requires_grad=True),dim=1)
    y=torch.tensor([0,0,1,1,2,3,4,5])
    loss=supcon(z,y);assert torch.isfinite(loss);loss.backward()
    assert float(supcon(z.detach(),torch.arange(8)))==0.
    print("CONTRAST_LOSS_TEST: OK",flush=True)
def eval_scores(net,X,H,E,idx):
    net.eval();out=[]
    with torch.inference_mode():
        for k in range(0,len(idx),32):
            i=idx[k:k+32];e=torch.from_numpy(E[i]).long()
            p,d,_,_=net(torch.from_numpy(X[i]),torch.from_numpy(H[i]),e)
            p=p.softmax(1);p[torch.arange(len(i)),e]=0
            best,alt=p.max(1);out.extend(zip((best*d.sigmoid()).tolist(),alt.tolist()))
    return np.asarray(out)
def train(folder,arm,X,H,E,Y,S,parts,epochs):
    f,c,d=parts;torch.manual_seed(762);rng=np.random.default_rng(762)
    net=ContrastNet(folder);trainable=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":[p for p in net.enc.parameters() if p.requires_grad],"lr":2e-5},{"params":[p for name,p in net.named_parameters() if not name.startswith("enc.")],"lr":8e-4}],weight_decay=.01)
    for ep in range(epochs):
        net.train();net.enc.eval();losses=[];cons=[];margins=[]
        for st in np.array_split(rng.permutation(f),int(np.ceil(len(f)/24))):
            x=torch.from_numpy(X[st]);h=torch.from_numpy(H[st]);e=torch.from_numpy(E[st]).long();y=torch.from_numpy(Y[st]).long()
            p,det,a,z=net(x,h,e);err=(e!=y).float()
            ce=F.cross_entropy(p,y);bce=F.binary_cross_entropy_with_logits(det,err,reduction="none")
            w=torch.where(err>0,1.5,1.+3*det.detach().sigmoid()**2)
            loss=ce+(bce*w).mean()+.35*F.binary_cross_entropy_with_logits(a,ATTR[y])
            contrast=supcon(z,y)
            actual=p.gather(1,y[:,None]).squeeze(1)
            # For clean speech repel the strongest incorrect phone; for an
            # actual substitution repel the canonical target, not an arbitrary accent.
            rival=p.masked_fill(F.one_hot(y,39).bool(),-1e4).max(1).values
            canonical=p.gather(1,e[:,None]).squeeze(1)
            rival=torch.where(err>0,torch.maximum(rival,canonical),rival)
            margin=F.relu(.8-actual+rival).mean()
            if arm=="contrastive_margin":loss=loss+.25*contrast+.30*margin
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(trainable,2.);opt.step()
            losses.append(float(loss.detach()));cons.append(float(contrast.detach()));margins.append(float(margin.detach()))
        print("CONTRAST_EPOCH",json.dumps(dict(arm=arm,epoch=ep+1,updates=len(losses),loss=float(np.mean(losses)),contrast=float(np.mean(cons)),margin=float(np.mean(margins)))),flush=True)
    co=eval_scores(net,X,H,E,c);vo=eval_scores(net,X,H,E,d)
    report(arm,co,vo,E,Y,S,c,d)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--epochs",type=int,default=3);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    X,H,E,Y,S,parts=collect(a.work)
    folder=snapshot_download("Peacockery/hubert-base-phoneme-en",revision=PIN,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    for arm in ("matched_multitask","contrastive_margin"):train(folder,arm,X,H,E,Y,S,parts,a.epochs)
if __name__=="__main__":main()
