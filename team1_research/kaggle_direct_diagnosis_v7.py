"""Direct detection + conditional diagnosis, speaker-group crossfit.
L2-ARCTIC noncommercial research only; no data or weights exported.
All matched known clean/substitution slots, automatic spans for production-like
inputs. Gold-span comparison is an oracle diagnostic, never a deployable arm.
Two GPUs extract complementary representations once, then independent expected
phone experts with neural, contrastive, and hard-negative triplet objectives.
DecisionLab meta-model fits out-of-fold predictions from fit speakers only.
"""
import argparse,collections,concurrent.futures as cf,gc,hashlib,json,math,tempfile,traceback,re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from transformers import AutoModel
from huggingface_hub import snapshot_download,HfApi
from learner_boundary_experts import PHONES,SPLIT,parse,acoustic
from full_l2_target_experts import tree,sha_file
from decisionlab_score_audit import choose,stats,cluster_ci

PINS={"hubert":("facebook/hubert-large-ls960-ft",None),
      "wavlm":("microsoft/wavlm-base-plus","4c66d4806a428f2e922ccfa1a962776e232d487b")}
KINDS=("joint","contrast","triplet")
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def atomic(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)
def collect(root,cap):
    rows=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        clips=sorted(clips,key=lambda t:hashlib.sha256(('direct-v5:'+t[0].stem).encode()).digest())[:cap]
        for g,a,w in clips:
            audit["attempted"]+=1
            gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"]
            auto=parse(a.read_text(encoding="utf-8-sig"))
            if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:
                audit["mismatch"]+=1;continue
            digest=sha_file(w)
            if digest in seen:
                if seen[digest]!=sp:raise ValueError("cross speaker duplicate")
                continue
            seen[digest]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768
            if sr!=16000:
                q=math.gcd(sr,16000);x=resample_poly(x,16000//q,sr//q).astype("f")
            dur=len(x)/16000
            if not .5<=dur<=15 or not np.isfinite(x).all() or x.std()<1e-5:continue
            pairs=[]
            for r,t in zip(gold,auto):
                _,e,y,k,l,h=r;al,ah=t[4:]
                if k not in ("none","substitution") or min(e,y)<0:continue
                if not(0<=l<h<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(h-l,ah-al)>=.02):continue
                h=min(h,dur);ah=min(ah,dur)
                pairs.append((e,y,l,h,al,ah))
            if pairs:
                x=(x-x.mean())/max(x.std(),1e-5)
                rows.append((sp,x,pairs))
                audit["clips"]+=1;audit["slots"]+=len(pairs)
        emit("DIRECT_DATA_PROGRESS",speakers=len({r[0] for r in rows}),**audit)
    E,Y,S=np.array([p[0] for r in rows for p in r[2]]),np.array([p[1] for r in rows for p in r[2]]),np.array([r[0] for r in rows for p in r[2]])
    split=np.array([SPLIT[s] for s in S]);parts=[np.flatnonzero(split==k) for k in ("fit","cal","dev")]
    assert all(len(i)>1000 for i in parts) and len(set(S))==24
    assert all(not set(S[a])&set(S[b]) for a,b in ((parts[0],parts[1]),(parts[0],parts[2]),(parts[1],parts[2])))
    emit("DIRECT_DATA",audit=dict(audit),splits=[{"slots":len(i),"errors":int((E[i]!=Y[i]).sum()),"speakers":len(set(S[i]))} for i in parts])
    return rows,E,Y,S,parts

def pool(h,t,l,r):
    # Preserve temporal subregions instead of only one phone mean.
    center=(l+r)/2;ids=np.flatnonzero((t>=l)&(t<r))
    if not len(ids):ids=np.array([np.argmin(abs(t-center))])
    mid=h[ids]
    a=mid[:max(1,(len(mid)+1)//2)].mean(0)
    b=mid[len(mid)//2:].mean(0)
    return np.r_[mid.mean(0),b-a].astype(np.float16)
def extract(gpu,kind,folder,rows):
    torch.cuda.set_device(gpu);device=f"cuda:{gpu}"
    emit("DIRECT_STAGE",stage="load_"+kind)
    net=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
        use_safetensors=Path(folder,"model.safetensors").exists(),weights_only=True,attn_implementation="eager").to(device).eval()
    stride,rf=1,1
    for k,s in zip(net.config.conv_kernel,net.config.conv_stride):
        rf+=(k-1)*stride;stride*=s
    emit("DIRECT_STAGE",stage="smoke_"+kind)
    with torch.inference_mode():
        probe=torch.sin(torch.arange(16000,device=device,dtype=torch.float32)*.03)[None,:]
        hs=net(probe,output_hidden_states=True).hidden_states
        assert hs[-1].shape[-1]==net.config.hidden_size and torch.isfinite(hs[-1]).all()
        del hs,probe
    emit("DIRECT_STAGE",stage="extract_"+kind)
    n=sum(len(r[2]) for r in rows);width=net.config.hidden_size*4
    A=np.empty((n,width),np.float16);G=np.empty_like(A);pos=0
    with torch.inference_mode():
        for st in range(0,len(rows),1):
            rr=rows[st:st+1];lens=torch.tensor([len(r[1]) for r in rr],device=device)
            x=torch.zeros((len(rr),int(lens.max())),device=device)
            for i,r in enumerate(rr):x[i,:len(r[1])]=torch.from_numpy(r[1]).to(device)
            mask=torch.arange(x.shape[1],device=device)[None,:]<lens[:,None]
            # Unpadded batch-one FP32 avoids half-precision and padding-related kernel failures.
            hs=net(x,output_hidden_states=True).hidden_states
            assert torch.isfinite(hs[-1]).all()
            layers=[hs[len(hs)*2//3].float().cpu().numpy(),hs[-1].float().cpu().numpy()]
            for i,r in enumerate(rr):
                nf=(len(r[1])-rf)//stride+1;t=(np.arange(nf)*stride+(rf-1)/2)/16000
                for _,_,l,h,al,ah in r[2]:
                    A[pos]=np.concatenate([pool(v[i,:nf],t,al,ah) for v in layers])
                    G[pos]=np.concatenate([pool(v[i,:nf],t,l,h) for v in layers])
                    pos+=1
            if st%100==0:emit("DIRECT_FEATURES",encoder=kind,clips=st,slots=pos,total=n)
    assert pos==n and np.isfinite(A).all() and np.isfinite(G).all()
    return A,G

def physical(rows):
    A=[];G=[]
    # Only measured signal features, never expected or observed identity as input.
    for _,x,ps in rows:
        for _,_,l,h,al,ah in ps:
            A.append(acoustic(x,al,ah));G.append(acoustic(x,l,h))
    return np.stack(A),np.stack(G)

class Expert(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,48))
        self.err=nn.Linear(48,1);self.alt=nn.Linear(48,39)
    def forward(self,x):
        z=self.net(x)
        return self.err(z).flatten(),self.alt(z),z
def metric_loss(z,y,kind):
    q=F.normalize(z.float(),dim=1);sim=q@q.T
    same=(y[:,None]==y[None,:])&~torch.eye(len(y),device=y.device,dtype=torch.bool)
    diff=y[:,None]!=y[None,:]
    valid=same.any(1)&diff.any(1)
    if not valid.any():return z.sum()*0
    if kind=="triplet":
        pos=sim.masked_fill(~same,torch.inf).min(1).values[valid]
        neg=sim.masked_fill(~diff,-torch.inf).max(1).values[valid]
        return F.relu(.2+neg-pos).mean()
    s=sim/.1;eligible=~torch.eye(len(y),device=y.device,dtype=torch.bool)
    den=torch.logsumexp(s[valid].masked_fill(~eligible[valid],-torch.inf),dim=1)
    num=torch.where(same[valid],s[valid],0.).sum(1)/same[valid].sum(1)
    return (den-num).mean()

def bank(X,E,Y,S,tr,te,kind,gpu):
    device=f"cuda:{gpu}";torch.cuda.set_device(gpu)
    # Unsupported expected phones/alternatives cannot produce a diagnosis.
    det=np.full(len(te),np.nan,np.float32);alt=np.full((len(te),39),np.nan,np.float32)
    support=[]
    for k in range(39):
        t=tr[E[tr]==k];q=np.flatnonzero(E[te]==k)
        if not len(q) or len(t)<40:continue
        y=Y[t];err=y!=k
        if err.sum()<10 or (~err).sum()<20 or len(set(S[t][err]))<2:continue
        labs,cnt=np.unique(y[err],return_counts=True)
        allowed=labs[cnt>=3]
        if not len(allowed):continue
        # Statistics fitted on training rows of the expert, not held speakers.
        z=X[t].astype("f");mu=z.mean(0);sd=z.std(0).clip(.02)
        z=((z-mu)/sd).clip(-8,8)
        h=((X[te[q]].astype("f")-mu)/sd).clip(-8,8)
        x=torch.tensor(z,device=device);v=torch.tensor(h,device=device);yy=torch.tensor(y,device=device)
        em=yy!=k;allowed_t=torch.tensor(allowed,device=device)
        mask=torch.zeros(39,dtype=torch.bool,device=device);mask[allowed_t]=True
        torch.manual_seed(762+k);net=Expert(x.shape[1]).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=.01)
        weight=torch.tensor(min(8.,float((~err).sum()/err.sum())),device=device)
        for ep in range(12):
            net.train()
            for ix in torch.randperm(len(x),device=device).split(96):
                d,p,u=net(x[ix]);tgt=em[ix]
                loss=F.binary_cross_entropy_with_logits(d,tgt.float(),pos_weight=weight)
                sub=tgt&mask[yy[ix]]
                if sub.any():
                    loss=loss+F.cross_entropy(p[sub].masked_fill(~mask,-1e4),yy[ix][sub])
                if kind!="joint":loss=loss+.15*metric_loss(u,yy[ix],kind)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        net.eval()
        with torch.no_grad():
            d,p,_=net(v)
            det[q]=d.sigmoid().cpu().numpy()
            alt[q]=p.masked_fill(~mask,-1e4).softmax(1).cpu().numpy()
        support.append(k)
    return det,alt,support

def pfeatures(d,p,E):
    valid=np.isfinite(d)&np.isfinite(p).all(1)
    a=np.where(valid[:,None],p,-1).argmax(1)
    s=np.where(valid,p.max(1),0.)
    # Top alternative and confidence, entropy, second-best gap, disagreement.
    q=np.nan_to_num(p,nan=0.);best=np.sort(q,axis=1)[:,-2:]
    z=np.c_[np.nan_to_num(d,nan=-1.),s,best[:,1]-best[:,0],-(q*np.log(q.clip(1e-8,1))).sum(1),valid.astype(float)]
    return a,valid,z
def evaluate(name,score,truth,event,clean,S,c,d):
    reports=[]
    for far in (.002,.01):
        g,f=choose(score[c],truth[c],event[c],clean[c],S[c],goal=.95,far=far)
        t=g[0] if g else np.inf
        m=stats(score[d],truth[d],event[d],clean[d],S[d],t)
        rec={"arm":name,"far_target":far,"cal_gate":g[1] if g else None,"dev":m,
             "frontier_dev":stats(score[d],truth[d],event[d],clean[d],S[d],f[0]) if f else None,
             "dev_ci":cluster_ci(score[d],truth[d],event[d],clean[d],S[d],t,n=300),
             "dev_average_precision":float(average_precision_score(truth[d],np.where(np.isfinite(score[d]),score[d],-1))) if truth[d].any() else None,
             "release_approved":False}
        reports.append(rec);emit("DIRECT_RESULT",**rec)
    return reports
def assess_arms(name,d0,p0,E,Y,S,f,c,d):
    alt,valid,z=pfeatures(d0,p0,E);event=E!=Y;clean=~event;truth=event&(alt==Y)
    return evaluate(name+"_detect",np.where(valid,d0,-np.inf),event,event,clean,S,c,d)+evaluate(name+"_exact",np.where(valid,d0*np.nan_to_num(p0,nan=0.).max(1),-np.inf),truth,event,clean,S,c,d)
def fit_arm(X,E,Y,S,parts,kind,gpu):
    f,c,d=parts;det=np.full(len(E),np.nan,np.float32);alt=np.full((len(E),39),np.nan,np.float32)
    for tr,va in GroupKFold(3).split(f,groups=S[f]):
        dd,pp,_=bank(X,E,Y,S,f[tr],f[va],kind,gpu);det[f[va]]=dd;alt[f[va]]=pp
    h=np.r_[c,d];dd,pp,sup=bank(X,E,Y,S,f,h,kind,gpu);det[h]=dd;alt[h]=pp
    emit("DIRECT_SUPPORT",arm=kind,supported=[PHONES[k] for k in sup],fit_oof=float(np.isfinite(det[f]).mean()),dev=float(np.isfinite(det[d]).mean()))
    return det,alt
def stacking(preds,E,Y,S,parts):
    f,c,d=parts;event=E!=Y;clean=~event
    # Alternative candidate chosen by an unweighted average of available
    # conditionally trained expert probabilities; disagreement features learned.
    pp=np.stack([p for _,p in preds]);dd=np.stack([q for q,_ in preds])
    ok=np.isfinite(dd);n=ok.sum(0)
    avg=np.nansum(pp,axis=0)/np.maximum(n[:,None],1);candidate=avg.argmax(1)
    top=avg.max(1);zs=[]
    for det,p in preds:
        a,v,z=pfeatures(det,p,E);zs.extend([z,(a==candidate)[:,None].astype(float)])
    X=np.concatenate([*zs,top[:,None],n[:,None],np.eye(39)[E]],axis=1)
    truth=event&(candidate==Y);result=[]
    for kind in ("lr","hgb"):
        for task,y in (("detect",event),("exact",truth)):
            train=f[n[f]>0]
            m=LogisticRegression(C=.3,max_iter=300) if kind=="lr" else HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,l2_regularization=5,random_state=762)
            m.fit(X[train],y[train]);s=np.full(len(E),-np.inf);h=np.r_[c,d];h=h[n[h]>0];s[h]=m.predict_proba(X[h])[:,1]
            result.extend(evaluate("stack_"+kind+"_"+task,s,y,event,clean,S,c,d))
    return result

def selftest():
    z=torch.randn(5,6);y=torch.tensor([1,1,2,2,3])
    assert all(torch.isfinite(metric_loss(z,y,k)) for k in ("contrast","triplet"))
    a=np.arange(12).reshape(4,3);assert pool(a,np.arange(4),0.,3.).shape==(6,)
    d=np.array([.3,np.nan]);p=np.zeros((2,39));p[0,3]=1;p[1]=np.nan
    a,v,_=pfeatures(d,p,np.array([1,2]));assert a[0]==3 and v.tolist()==[True,False]

from verifier_thresholds import select_threshold
from physical_multiscale import ATTR
class PooledIdentity(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(d,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.2),nn.Linear(192,96),nn.GELU())
        self.phone=nn.Linear(96,39);self.attr=nn.Linear(96,ATTR.shape[1])
        self.det=nn.Sequential(nn.Linear(96+39,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,x,e):
        h=self.enc(x)
        return self.phone(h),self.attr(h),self.det(torch.cat([h,F.one_hot(e,39).float()],1)).squeeze(1)
def pooled(A,G,E,Y,S,tr,te,mode,gpu):
    assert not set(S[tr])&set(S[te])
    device=f"cuda:{gpu}";torch.cuda.set_device(gpu)
    # Keep the high-dimensional arrays in CPU half precision. Only batches
    # are converted to float32 and moved to the GPU.
    mu=np.zeros(A.shape[1],dtype="d");sq=np.zeros_like(mu);n=0
    views=[A,G] if mode=="mixed" else [A]
    for view in views:
        for ix in np.array_split(tr,max(1,math.ceil(len(tr)/512))):
            v=view[ix].astype("f");mu+=v.sum(0,dtype="d");sq+=np.square(v).sum(0,dtype="d");n+=len(ix)
    mu=(mu/n).astype("f");sd=np.sqrt(np.maximum(sq/n-mu.astype("d")**2,.0004)).astype("f")
    def batch(ix,view):return torch.from_numpy(np.clip((view[ix].astype("f")-mu)/sd,-10,10)).to(device)
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=PooledIdentity(A.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.025)
    attr=torch.from_numpy(ATTR.astype("f")).to(device)
    freq=np.bincount(Y[tr],minlength=39);weights=torch.tensor(np.clip((freq.mean()/np.maximum(freq,1))**.35,.5,4),dtype=torch.float32,device=device)
    for ep in range(10):
        net.train();order=rng.permutation(tr)
        for st in range(0,len(order),192):
            ix=order[st:st+192];e=torch.from_numpy(E[ix].astype("int64")).to(device);y=torch.from_numpy(Y[ix].astype("int64")).to(device)
            view=G if mode=="mixed" and (st//192+ep)%2 else A
            q,a,d=net(batch(ix,view),e);err=e!=y
            loss=F.cross_entropy(q,y,weight=weights)+.25*F.binary_cross_entropy_with_logits(a,attr[y])
            loss=loss+.6*(F.binary_cross_entropy_with_logits(d,err.float(),reduction="none")*torch.where(err,3.,1.)).mean()
            if mode=="margin":
                other=q.masked_fill(F.one_hot(y,39).bool(),-1e4).max(1).values;correct=q.gather(1,y[:,None]).flatten()
                loss=loss+.5*F.softplus(other-correct+.5).mean()
                if (~err).any():
                    z=d[~err];loss=loss+.4*F.softplus(z.topk(min(12,len(z))).values+1.).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if ep in (0,4,9):emit("DIRECT_POOL_EPOCH",mode=mode,epoch=ep+1,fit_positions=len(tr))
    net.eval();out=[]
    with torch.inference_mode():
        for st in range(0,len(te),512):
            ix=te[st:st+512];e=torch.from_numpy(E[ix].astype("int64")).to(device)
            q,a,d=net(batch(ix,A),e)
            out.append(np.c_[q.softmax(1).cpu().numpy(),a.sigmoid().cpu().numpy(),d.sigmoid().cpu().numpy()])
    return np.concatenate(out)
def pooled_oof(A,G,E,Y,S,parts,mode,gpu):
    f,c,d=parts;out=np.full((len(E),40+ATTR.shape[1]),np.nan,np.float32)
    for tr,va in GroupKFold(3).split(f,groups=S[f]):
        out[f[va]]=pooled(A,G,E,Y,S,f[tr],f[va],mode,gpu)
    h=np.r_[c,d];out[h]=pooled(A,G,E,Y,S,f,h,mode,gpu)
    assert np.isfinite(out).all()
    return out
def pooled_compare(P,expert,E,Y,S,parts,mode):
    f,c,d=parts;i=np.arange(len(E));p=P[:,:39].copy();can=p[i,E].copy();p[i,E]=0
    det=P[:,-1];attrs=P[:,39:-1];comp=np.exp(np.log(np.clip(np.where(ATTR[None,:,:]>0,attrs[:,None,:],1-attrs[:,None,:]),.001,1)).mean(2))
    ed,ep=expert;valid=np.isfinite(ed)&np.isfinite(ep).all(1)
    ep=np.nan_to_num(ep,nan=0.);ed=np.nan_to_num(ed,nan=0.)
    # Raw identity probabilities, specialist conditional probabilities, and
    # phonological consistency. Candidate union never accesses held labels.
    a=p*det[:,None];b=ep*ed[:,None];mix=np.where(valid[:,None],.5*a+.5*b,a)
    event=E!=Y;clean=~event;g=event.astype(int)
    def report(name,score,alt):
        truth=event&(alt==Y);result=[]
        for goal,pr,rr,far,obj in [("strict",.95,.60,.002,"recall"),("stage1",.60,.60,.05,"recall"),("recall50",0.,.50,1.,"precision"),("far002",0.,0.,.002,"recall")]:
            t=select_threshold(score[c],truth[c],event[c],g[c],S[c],pr,rr,far,objective=obj,wilson_min=.8 if goal=="strict" else 0.)
            rec=dict(arm=mode+"_"+name,policy=goal,threshold=t,cal=None if t is None else stats(score[c],truth[c],event[c],clean[c],S[c],t),dev=stats(score[d],truth[d],event[d],clean[d],S[d],t if t is not None else np.inf),ap=float(average_precision_score(truth[d],score[d])),release_approved=False)
            emit("DIRECT_RESULT",**rec);result.append(rec)
        return result
    result=[]
    for name,q in [("identity",p),("identity_det",a),("phonology",a*comp),("expert_blend",mix)]:
        alt=q.argmax(1);result.extend(report(name,q[i,alt],alt))
    # Fit candidate correctness on out-of-speaker predictions. Fixed top 5
    # union ranked by blended evidence, with canonical competitor removed.
    order=np.argsort(-mix,axis=1,kind="stable")[:,:5]
    one=np.eye(39,dtype="f")
    z=[]
    for k in range(5):
        alt=order[:,k];z.append(np.c_[p[i,alt],can,det,p[i,alt]-can,comp[i,alt],ep[i,alt],ed,valid.astype(float),mix[i,alt],np.full(len(E),k),one[E],one[alt]])
    z=np.stack(z,axis=1);y=(order==Y[:,None])&event[:,None]
    assert y[f].any()
    for name,m in [("candidate_lr",LogisticRegression(C=.2,max_iter=300)),("candidate_hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762))]:
        m.fit(z[f].reshape(-1,z.shape[2]),y[f].ravel())
        q=m.predict_proba(z.reshape(-1,z.shape[2]))[:,1].reshape(len(E),5)
        k=q.argmax(1);result.extend(report(name,q[i,k],order[i,k]))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--selftest",action="store_true");p.add_argument("--cap",type=int,default=60);a=p.parse_args();assert 20<=a.cap<=150
    selftest()
    if a.selftest:return
    assert torch.cuda.device_count()==2;torch.set_num_threads(2)
    assert tuple(map(int,torch.__version__.split("+")[0].split(".")[:2]))>=(2,6),"torch safe loading requirement"
    emit("DIRECT_STAGE",stage="gpu_ready",devices=torch.cuda.device_count(),cap_per_speaker=a.cap)
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="direct-mdd-") as tmp:
        emit("DIRECT_STAGE",stage="collect")
        rows,E,Y,S,parts=collect(Path(tmp),a.cap)
        emit("DIRECT_STAGE",stage="download_encoders")
        folders={}
        for k,(repo,rev) in PINS.items():
            info=HfApi(token=False).model_info(repo,revision=rev,files_metadata=True)
            assert re.fullmatch(r"[0-9a-f]{40}",info.sha) and not info.private and not info.gated
            emit("DIRECT_SOURCE",encoder=k,revision=info.sha)
            folders[k]=snapshot_download(repo,revision=info.sha,allow_patterns=["config.json","model.safetensors","pytorch_model.bin"])
        # Independent devices, sequential extraction isolates the failing encoder.
        (ha,hg)=extract(0,"hubert",folders["hubert"],rows);gc.collect();torch.cuda.empty_cache()
        (wa,wg)=extract(1,"wavlm",folders["wavlm"],rows);gc.collect();torch.cuda.empty_cache()
        emit("DIRECT_STAGE",stage="physical_features")
        pa,pg=physical(rows);del rows;gc.collect()
        # Real automatic spans first. Gold only as a separate error-localization oracle.
        A=np.concatenate([ha,wa,pa.astype(np.float16)],axis=1);del ha,wa,pa
        G=np.concatenate([hg,wg,pg.astype(np.float16)],axis=1);del hg,wg,pg
        reports=[]
        # Same cap, same corpus and same expert baseline as Direct V6.
        emit("DIRECT_STAGE",stage="fit_joint_reference")
        expert=fit_arm(A,E,Y,S,parts,"joint",0)
        reports.extend(assess_arms("v6_auto_joint_reference",*expert,E,Y,S,*parts))
        atomic(a.out/"direct_summary.json",{"status":"partial","reports":reports,"release_approved":False})
        for j,mode in enumerate(("auto","mixed","margin")):
            emit("DIRECT_STAGE",stage="pooled_"+mode)
            P=pooled_oof(A,G,E,Y,S,parts,mode,j%2)
            reports.extend(pooled_compare(P,expert,E,Y,S,parts,mode))
            atomic(a.out/"direct_summary.json",{"status":"partial","reports":reports,"release_approved":False})
        atomic(a.out/"direct_summary.json",{"status":"completed","reports":reports,"scope":"known matched substitutions only; gold oracle not deployable; six reused dev speakers","release_approved":False})
        emit("DIRECT_COMPLETE",reports=len(reports))
if __name__=="__main__":
    try:main()
    except Exception as e:
        # No raw exception text, paths, records or credentials in exported logs.
        msg=str(e).lower()
        category=next((k for k,terms in [("cuda_oom",("out of memory",)),("dtype",("same dtype","scalar type","mat1 and mat2")),("mask",("attention_mask","mask shape")),("checkpoint",("state_dict","safetensor","checkpoint")),("shape",("shape","size mismatch","dimension")),("cuda",("cuda","cublas","cudnn")),("network",("timeout","connection"))] if any(t in msg for t in terms)),"other")
        frames=[dict(file=Path(f.filename).name,func=f.name,line=f.lineno) for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).name in ("kaggle_direct_diagnosis_v7.py","modeling_hubert.py","modeling_wavlm.py","modeling_utils.py","functional.py")][-8:]
        emit("DIRECT_SAFE_ERROR",error_type=type(e).__name__,category=category,frames=frames)
        raise SystemExit(1)
