"""Direct detection + conditional diagnosis, speaker-group crossfit.
L2-ARCTIC noncommercial research only; no data or weights exported.
All matched known clean/substitution slots, automatic spans for production-like
inputs. Gold-span comparison is an oracle diagnostic, never a deployable arm.
Two GPUs extract complementary representations once, then independent expected
phone experts with neural, contrastive, and hard-negative triplet objectives.
DecisionLab meta-model fits out-of-fold predictions from fit speakers only.
"""
import argparse,collections,concurrent.futures as cf,gc,hashlib,json,math,tempfile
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
from sklearn.preprocessing import StandardScaler,normalize
from scipy.special import softmax
from transformers import AutoModelForCTC
from learner_boundary_experts import norm
from transformers import AutoModel
from huggingface_hub import snapshot_download
from learner_boundary_experts import PHONES,SPLIT,parse,acoustic
from full_l2_target_experts import tree,sha_file
from decisionlab_score_audit import choose,stats,cluster_ci

PINS={"hubert":("Peacockery/hubert-base-phoneme-en","132c3327b3150dc081f14035e1d31adb6db5074a"),
      "wavlm":("microsoft/wavlm-base-plus","4c66d4806a428f2e922ccfa1a962776e232d487b")}
KINDS=("joint","contrast","triplet")
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def atomic(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)
def collect(root):
    rows=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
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
            for pos,(r,t) in enumerate(zip(gold,auto)):
                _,e,y,k,l,h=r;al,ah=t[4:]
                if k not in ("none","substitution") or min(e,y)<0:continue
                if not(0<=l<h<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(h-l,ah-al)>=.02):continue
                h=min(h,dur);ah=min(ah,dur)
                pairs.append((e,y,l,h,al,ah,pos==len(gold)-1))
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
    net=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
        use_safetensors=Path(folder,"model.safetensors").exists(),weights_only=True).to(device).eval()
    stride,rf=1,1
    for k,s in zip(net.config.conv_kernel,net.config.conv_stride):
        rf+=(k-1)*stride;stride*=s
    n=sum(len(r[2]) for r in rows);width=256
    A=np.empty((n,width),np.float16);G=np.empty_like(A);pos=0
    # Fixed random projection: no fit/cal/dev leakage, 24x smaller feature cache.
    rng=np.random.default_rng(762);P=(rng.standard_normal((net.config.hidden_size*4,width)).astype("f")/np.sqrt(width))
    Pcpu=P;del P
    with torch.inference_mode():
        for st in range(0,len(rows),6):
            rr=rows[st:st+6];lens=torch.tensor([len(r[1]) for r in rr],device=device)
            x=torch.zeros((len(rr),int(lens.max())),device=device)
            for i,r in enumerate(rr):x[i,:len(r[1])]=torch.from_numpy(r[1]).to(device)
            mask=torch.arange(x.shape[1],device=device)[None,:]<lens[:,None]
            with torch.autocast("cuda",dtype=torch.float16):
                hs=net(x,attention_mask=mask.long(),output_hidden_states=True).hidden_states
            layers=[hs[len(hs)*2//3].float().cpu().numpy(),hs[-1].float().cpu().numpy()]
            for i,r in enumerate(rr):
                nf=(len(r[1])-rf)//stride+1;t=(np.arange(nf)*stride+(rf-1)/2)/16000
                for _,_,l,h,al,ah,_ in r[2]:
                    # Small fixed feature sketch: deterministic projection, never trained on dev.
                    A[pos]=(np.concatenate([pool(v[i,:nf],t,al,ah) for v in layers]).astype("f")@Pcpu).astype(np.float16)
                    G[pos]=(np.concatenate([pool(v[i,:nf],t,l,h) for v in layers]).astype("f")@Pcpu).astype(np.float16)
                    pos+=1
            if st%300==0:emit("DIRECT_FEATURES",encoder=kind,clips=st,slots=pos,total=n)
    assert pos==n and np.isfinite(A).all() and np.isfinite(G).all()
    return A,G

def physical(rows):
    A=[];G=[]
    # Only measured signal features, never expected or observed identity as input.
    for _,x,ps in rows:
        for _,_,l,h,al,ah,_ in ps:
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
        g,f=choose(score[c],truth[c],event[c],clean[c],S[c],goal=.90,far=far)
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


PAIR_LIST=[("AE","EH",False),("D","T",True),("IH","IY",False),("TH","T",False),("DH","D",False),("V","W",False)]
def pair_audit(name,score,alt,E,Y,S,cal,dev,final_slot):
    event=E!=Y;clean=~event;truth=event&(alt==Y)
    gate,front=choose(score[cal],truth[cal],event[cal],clean[cal],S[cal],goal=.90,far=.01)
    thresholds=[("strict",gate[0] if gate else np.inf),("frontier",front[0] if front else np.inf)]
    rows=[]
    for policy,t in thresholds:
        for a,b,last in PAIR_LIST:
            for e,y in ((a,b),(b,a)):
                i,j=PHONES.index(e),PHONES.index(y)
                ix=dev[(E[dev]==i)&((Y[dev]==i)|(Y[dev]==j))]
                if last:ix=ix[final_slot[ix]]
                err=Y[ix]==j;cl=~err;known=alt[ix]==j;alert=np.isfinite(score[ix])&(score[ix]>=t)
                # Mutually exclusive for target errors, including unsupported cases.
                available=np.isfinite(score[ix])
                right=err&known&available
                row={"arm":name,"policy":policy,"direction":e+"->"+y,"final_utterance_phone_only":last,
                     "errors":int(err.sum()),"clean":int(cl.sum()),"speakers":len(set(S[ix])),
                     "correct_alternative_and_alert":int((right&alert).sum()),
                     "correct_alternative_but_silent":int((right&~alert).sum()),
                     "wrong_alternative":int((err&available&~known).sum()),
                     "unsupported":int((err&~available).sum()),
                     "clean_false_alert":int((cl&alert).sum())}
                assert sum(row[k] for k in ("correct_alternative_and_alert","correct_alternative_but_silent","wrong_alternative","unsupported"))==row["errors"]
                rows.append(row);emit("PAIR_AUDIT",**row)
    return rows

def ctc_span(folder,rows):
    # A proxy: pretrained observed-phone CTC evidence on exactly the same
    # automatic spans as B and C; not the trained v3 end-to-end decoder.
    device="cuda:0";torch.cuda.set_device(0)
    net=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).to(device).eval()
    vocab=json.loads(Path(folder,"vocab.json").read_text())
    ids={norm(k):v for k,v in vocab.items() if norm(k) in PHONES}
    assert len(ids)==39
    ix=torch.tensor([ids[k] for k in PHONES],device=device)
    st,rf=1,1
    for k,s in zip(net.config.conv_kernel,net.config.conv_stride):rf+=(k-1)*st;st*=s
    out=[]
    with torch.inference_mode():
        for s in range(0,len(rows),6):
            rr=rows[s:s+6];lens=torch.tensor([len(r[1]) for r in rr],device=device)
            x=torch.zeros((len(rr),int(lens.max())),device=device)
            for i,r in enumerate(rr):x[i,:len(r[1])]=torch.from_numpy(r[1]).to(device)
            mask=torch.arange(x.shape[1],device=device)[None,:]<lens[:,None]
            with torch.autocast("cuda",dtype=torch.float16):z=net(x,attention_mask=mask.long()).logits
            q=z.float().softmax(-1).index_select(-1,ix).cpu().numpy()
            for i,r in enumerate(rr):
                n=(len(r[1])-rf)//st+1;t=(np.arange(n)*st+(rf-1)/2)/16000
                for _,_,_,_,al,ah,_ in r[2]:
                    j=np.flatnonzero((t>=al)&(t<ah))
                    if not len(j):j=np.array([np.argmin(abs(t-(al+ah)/2))])
                    # Keep blank probability as lost evidence; renormalize phoneme identities only.
                    v=q[i,j].mean(0);out.append(v/max(1e-8,v.sum()))
    del net;torch.cuda.empty_cache()
    return np.stack(out)

def alternatives(p,E):
    q=p.copy();q[np.arange(len(E)),E]=0
    a=q.argmax(1);s=q.max(1);det=1-p[np.arange(len(E)),E]
    return a,s,det

def retrieval_bank(X,E,Y,parts):
    f,c,d=parts;h=np.r_[c,d];sc=StandardScaler().fit(X[f].astype("f"))
    a=normalize(sc.transform(X[f].astype("f")).clip(-8,8))
    b=normalize(sc.transform(X[h].astype("f")).clip(-8,8))
    scores=np.full((len(h),39),-1e5,np.float32)
    # GPU class-conditioned nearest examples, not a free sequence PER-MDD decoder.
    device="cuda:1";torch.cuda.set_device(1)
    for k in range(39):
        v=a[Y[f]==k]
        if not len(v):continue
        v=torch.tensor(v,device=device,dtype=torch.float16);k0=min(7,len(v))
        for st in range(0,len(b),256):
            q=torch.tensor(b[st:st+256],device=device,dtype=torch.float16)
            scores[st:st+len(q),k]=(q@v.T).topk(k0,dim=1).values.float().mean(1).cpu().numpy()
    p=np.full((len(E),39),np.nan,np.float32);p[h]=softmax(scores*12,axis=1)
    return p

def compare(name,p,E,Y,S,parts,final):
    f,c,d=parts;ev=E!=Y;cl=~ev
    valid=np.isfinite(p).all(1);q=np.nan_to_num(p,nan=0)
    alt,s,det=alternatives(q,E);s=np.where(valid,s,-np.inf);det=np.where(valid,det,-np.inf)
    result=evaluate(name+"_exact",s,ev&(alt==Y),ev,cl,S,c,d)+evaluate(name+"_detect",det,ev,ev,cl,S,c,d)
    return result,pair_audit(name,s,alt,E,Y,S,c,d,final)


def selftest():
    z=torch.randn(5,6);y=torch.tensor([1,1,2,2,3])
    assert all(torch.isfinite(metric_loss(z,y,k)) for k in ("contrast","triplet"))
    a=np.arange(12).reshape(4,3);assert pool(a,np.arange(4),0.,3.).shape==(6,)
    d=np.array([.3,np.nan]);p=np.zeros((2,39));p[0,3]=1;p[1]=np.nan
    a,v,_=pfeatures(d,p,np.array([1,2]));assert a[0]==3 and v.tolist()==[True,False]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--selftest",action="store_true");a=p.parse_args()
    selftest()
    if a.selftest:return
    assert torch.cuda.device_count()==2;torch.set_num_threads(2)
    emit("COMMON_START",gpu_count=2)
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="direct-mdd-") as tmp:
        rows,E,Y,S,parts=collect(Path(tmp))
        final=np.array([p[-1] for r in rows for p in r[2]],dtype=bool)
        folders={k:snapshot_download(repo,revision=rev,allow_patterns=["config.json","model.safetensors","pytorch_model.bin","vocab.json"]) for k,(repo,rev) in PINS.items()}
        reports=[];pairs=[]
        def save(status):
            atomic(a.out/"common_summary.json",{"status":status,"reports":reports,"pair_audit":pairs,
              "cohort":{"slots":len(E),"dev":len(parts[2]),"dev_errors":int((E[parts[2]]!=Y[parts[2]]).sum()),"speakers":24},
              "scope":"same matched auto spans; A pretrained CTC proxy; C span retrieval proxy; D/T utterance-final only; no deployment","release_approved":False})
        try:
            pp=ctc_span(folders["hubert"],rows)
            r,p=compare("A_ctc_span_proxy",pp,E,Y,S,parts,final);reports.extend(r);pairs.extend(p);save("partial")
            with cf.ThreadPoolExecutor(2) as pooler:
                jobs=[pooler.submit(extract,i,k,folders[k],rows) for i,k in enumerate(PINS)]
                (ha,hg),(wa,wg)=[j.result() for j in jobs]
            pa,pg=physical(rows);del rows;gc.collect()
            A=np.concatenate([ha,wa,pa.astype(np.float16)],axis=1);del ha,wa,pa
            G=np.concatenate([hg,wg,pg.astype(np.float16)],axis=1);del hg,wg,pg
            cp=retrieval_bank(A,E,Y,parts);r,p=compare("C_span_retrieval",cp,E,Y,S,parts,final);reports.extend(r);pairs.extend(p);save("partial")
            preds=[]
            for name,kind,X,gpu in (("B_joint","joint",A,0),("B_contrast","contrast",A,1),("B_triplet","triplet",A,0),("B_gold_oracle","joint",G,1)):
                det,pr=fit_arm(X,E,Y,S,parts,kind,gpu)
                reports.extend(assess_arms(name,det,pr,E,Y,S,*parts))
                alt,valid,_=pfeatures(det,pr,E);score=np.where(valid,det*np.nan_to_num(pr,nan=0.).max(1),-np.inf)
                pairs.extend(pair_audit(name,score,alt,E,Y,S,parts[1],parts[2],final))
                if name!="B_gold_oracle":preds.append((det,pr))
                save("partial")
            reports.extend(stacking(preds,E,Y,S,parts));save("completed")
        except Exception as e:
            import traceback
            emit("COMMON_ERROR",type=type(e).__name__,frames=[{"file":Path(x.filename).name,"line":x.lineno} for x in traceback.extract_tb(e.__traceback__)])
            save("partial_failed")
            # Preserve partial output for controller; no pretending full success.
            if not reports:raise
        emit("COMMON_COMPLETE",reports=len(reports),pair_rows=len(pairs))
if __name__=="__main__":main()
