"""Tri-Edit shared acoustic candidate bank, separate specialist decisions.
All learned heads train on four verifier speakers not used in encoder fit.
Multi-insertion exact ordered gap matching; max 3 inserted phones.
Private temporary bank only; no row level export.
"""
import collections,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sequence_multitask_ctc import ATTR,consensus,greedy
from tri_edit_graph import candidates,selftest as graph_selftest
ATTR=ATTR.numpy();EYE=np.eye(41,dtype="f")
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def kind(j,n,t):return "ins" if j>=n else "del" if t==(39,) else "sub"
def feature(z,lp,ref,j,t,item):
    w,near,q,s,c,joint=item; n=len(ref);i=j if j<n else j-n
    e=ref[j] if j<n else 40;prev=ref[i-1] if i else 40;next=ref[i+1] if j<n and i+1<n else ref[i] if j>=n and i<n else 40
    a=t[0];ww=near/max(near.sum(),1e-9);v=ww@z
    center=float(ww@np.arange(len(w)));spread=float(np.sqrt(ww@((np.arange(len(w))-center)**2)))
    aq=0 if a==39 else a+1;eq=0 if e==40 else e+1
    ph=lambda k:ATTR[k] if k<39 else np.zeros(ATTR.shape[1],dtype="f")
    cand=np.mean([ph(k) for k in t],axis=0);expected=ph(e)
    # 12 graph/acoustic scalars + 16 phonological values + context one-hot
    # plus dense audio embedding. No human spans or observed phones here.
    basic=np.array([s,c,joint,q[aq]-q[eq],q[aq],q[eq],w.sum(),spread,w.max(),len(t),i/max(1,n),float(a==39)],dtype="f")
    text=np.r_[EYE[e],EYE[prev],EYE[next],EYE[a],EYE[t[-1]],expected,cand].astype("f")
    return np.r_[np.clip(basic,-100,100),np.abs(expected-cand),text,v].astype("f")
def bank(net,parts,dev,deadline):
    rows=[];X=[];G=[];A=[];Y=[];K=[];audit=collections.Counter()
    net.eval()
    with torch.inference_mode():
        for part,rr in parts.items():
            for ix,r in enumerate(rr):
                if time.monotonic()>deadline:raise TimeoutError("tri graph budget")
                z,o=net(torch.from_numpy(r[2]).to(dev));z=z.float().cpu().numpy();lp=o.float().log_softmax(-1).cpu().numpy().astype("d")
                ref=[v-1 for v in r[3]];n=len(ref);golds=[() if e==y else (39,) if y==0 else (y-1,) for e,y in zip(r[3],r[6])]+[tuple(v-1 for v in g) for g in r[7]]
                pr,pg,_=consensus(r[3],greedy(o.cpu()))
                raw=[() if y is None or y==e else (39,) if y==0 else (y-1,) for e,y in zip(r[3],pr)]+[tuple(v-1 for v in g) if g else () for g in pg]
                off=len(rows)
                for j,g in enumerate(golds):rows.append((part,r[1],j>=n,g,raw[j]))
                cs=candidates(lp,ref,dev)
                if cs is None:audit["uncovered"]+=1;continue
                for j,t,w,s,c,b in cs:
                    f=feature(z,lp,ref,j,t,(w[0],w[1],w[2],s,c,b));assert np.isfinite(f).all()
                    X.append(f);G.append(off+j);A.append(t);Y.append(t==golds[j]);K.append(kind(j,n,t))
                audit["clips"]+=1
                if ix%80==0:emit("DIRECT_FEATURES",part=part,clips=ix,groups=len(rows),candidates=len(X))
    assert X
    return dict(X=np.stack(X),G=np.array(G),A=A,Y=np.asarray(Y,dtype=bool),K=np.array(K),rows=rows,audit=dict(audit))
def metadata(b):
    rows=b["rows"];P=np.array([r[0] for r in rows]);S=np.array([r[1] for r in rows]);gap=np.array([r[2] for r in rows]);gold=[r[3] for r in rows];event=np.array([bool(g) for g in gold]);gd=np.array([g==(39,) for g in gold])
    return P,S,gap,gold,event,gd
def choose(b,s,mask):
    v=np.full(len(b["rows"]),-np.inf);pred=[() for _ in v];G=b["G"]
    for i in np.flatnonzero(mask&np.isfinite(s)):
        j=G[i]
        if s[i]>v[j]:v[j]=s[i];pred[j]=b["A"][i]
    return v,pred
def policies(b,s,pred,typ):
    P,S,gap,gold,event,gd=metadata(b);c=np.flatnonzero(P=="cal");d=np.flatnonzero(P=="dev")
    true=np.array([a==g and bool(g) for a,g in zip(pred,gold)])
    relevant=np.ones(len(P),bool) if typ=="all" else gap if typ=="ins" else ~gap
    target=event&relevant
    if typ=="del":target&=gd
    if typ=="sub":target&=~gd
    clean=~event&relevant
    # Other error types are FP, not correct or clean. Exact ordered gap
    # match is one event here; additionally report number of phones.
    allowed=np.array([bool(a) for a in pred])&relevant
    if typ=="del":allowed&=np.array([a==(39,) for a in pred])
    if typ=="sub":allowed&=np.array([a!=(39,) for a in pred])
    score=np.where(allowed,s,-np.inf);exact=true&target
    lengths=np.array([len(g) for g in gold],dtype=np.int32)
    def metric(ix,t):
        a=np.isfinite(score[ix])&(score[ix]>=t);hit=a&exact[ix];n=int(a.sum());tp=int(hit.sum());den=int(target[ix].sum())
        cf=int((a&clean[ix]).sum());totalphones=int(lengths[ix][target[ix]].sum());hitphones=int(lengths[ix][hit].sum())
        return dict(tp=tp,fp=n-tp,fn=den-tp,precision=tp/n if n else None,recall=tp/max(1,den),clean_far=cf/max(1,int(clean[ix].sum())),true_speakers=len(set(S[ix][hit])),exact_phone_recall=hitphones/max(1,totalphones))
    cs=score[c][np.isfinite(score[c])];ts=np.unique(np.r_[np.linspace(0,1,101),np.quantile(cs,np.linspace(0,1,201))]) if len(cs) else []
    trials=[(float(t),metric(c,t)) for t in ts];out={}
    for key,pr,rr,far in (("strict",.95,.60,.002),("stage1",.80,.15,.002),("far002",0.,0.,.002),("recall70",0.,.70,1.),("recall50",0.,.50,1.)):
        good=[]
        for t,m in trials:
            n=m["tp"]+m["fp"]
            if n<20 or m["true_speakers"]<3 or m["precision"] is None or m["precision"]<pr or m["recall"]<rr or m["clean_far"]>far:continue
            p=m["precision"];z=1.96
            if key=="strict" and (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)<.8:continue
            good.append((t,m))
        if good:
            t,m=max(good,key=lambda a:(a[1]["precision"],a[1]["recall"]) if key.startswith("recall") else (a[1]["recall"],a[1]["precision"]))
            out[key]=dict(threshold=t,cal=m,dev=metric(d,t))
        else:out[key]=None
    return out
def fit_predict(b,mask,cols,method,weights=None,soft=None):
    P,*_=metadata(b);f=np.flatnonzero(mask&(P[b["G"]]=="verifier"));X=b["X"][:,cols];y=b["Y"][f]
    if y.sum()<8 or (~y).sum()<20:return None
    if weights is None:weights=np.ones(len(b["Y"]),dtype="f")
    if method=="lr":
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=300));m.fit(X[f],y,logisticregression__sample_weight=weights[f])
    elif method=="hgb":
        m=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,l2_regularization=5,random_state=762).fit(X[f],y,sample_weight=weights[f])
    else:
        # Learn separate text and acoustic projections and their interaction.
        # Fixed original column layout; fit scalers only on verifier speakers.
        assert np.array_equal(cols,np.arange(b["X"].shape[1]))
        sc=StandardScaler().fit(X[f]);xx=sc.transform(X).astype("f")
        torch.manual_seed(762);width=64 if method=="joint64" else 96
        class Joint(nn.Module):
            def __init__(self):
                super().__init__();split=12+ATTR.shape[1];end=split+5*41+2*ATTR.shape[1]
                self.split=split;self.end=end
                self.audio=nn.Sequential(nn.Linear(xx.shape[1]-end+split,width),nn.GELU())
                self.text=nn.Sequential(nn.Linear(end-split,width),nn.GELU())
                self.head=nn.Sequential(nn.Linear(width*3,64),nn.GELU(),nn.Linear(64,1))
            def forward(self,x):
                a=self.audio(torch.cat([x[:,:self.split],x[:,self.end:]],1));t=self.text(x[:,self.split:self.end]);return self.head(torch.cat([a,t,a*t],1)).flatten()
        m=Joint();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02);rng=np.random.default_rng(762);targets=b["Y"].astype("f") if soft is None else soft
        for ep in range(8):
            for ids in np.array_split(rng.permutation(f),max(1,len(f)//256)):
                t=torch.from_numpy(targets[ids]);w=torch.from_numpy(weights[ids].astype("f"));q=m(torch.from_numpy(xx[ids]));loss=(F.binary_cross_entropy_with_logits(q,t,reduction="none")*w).mean();opt.zero_grad();loss.backward();opt.step()
        with torch.inference_mode():return np.concatenate([m(torch.from_numpy(x)).sigmoid().numpy() for x in np.array_split(xx,max(1,len(xx)//2048))])
    return m.predict_proba(X)[:,1]
def evaluate_arm(b,name,mask,s,typ):
    v,p=choose(b,s,mask);out=policies(b,v,p,typ);return dict(arm=name,kind=typ,policies=out,release_approved=False)
def run(net,parts,dev,deadline,name,root):
    b=bank(net,parts,dev,deadline);P,S,gap,gold,event,gd=metadata(b);K=b["K"];X=b["X"];y=b["Y"];allmask=np.ones(len(y),bool);single=np.array([len(t)==1 for t in b["A"]]);cols=np.arange(X.shape[1]);clean=~event[b["G"]]
    hard=np.where(y,2.,np.where(clean,3.,1.));wrong=np.where(y,2.,np.where(~clean,3.,1.))
    coverage=np.zeros(len(P),bool);coverage[b["G"][y]]=True
    support={}
    for part in ("verifier","cal","dev"):
        support[part]={}
        for k,m in (("sub",event&~gap&~gd),("del",event&gd),("ins",event&gap),("multi_insert",np.array([len(g)>1 for g in gold])&gap)):
            ix=(P==part)&m;support[part][k]=dict(gold=int(ix.sum()),covered=int((coverage&ix).sum()))
    emit("DIRECT_SUPPORT",arm=name,support=support,audit=b["audit"])
    results=[];best=None;teacher=None
    def add(tag,mask,cs,method,typ="all",weight=None):
        nonlocal best,teacher
        if time.monotonic()>deadline:results.append(dict(arm=tag,status="budget_blocked"));return
        s=fit_predict(b,mask,cs,method,weight)
        if s is None:results.append(dict(arm=tag,status="insufficient_fit"));return
        r=evaluate_arm(b,tag,mask,s,typ);r["status"]="completed";results.append(r)
        if typ=="all":
            v=r["policies"]["far002"];key=(v["cal"]["recall"] if v else 0.,float(average_precision_score(y[P[b["G"]]=="cal"],s[P[b["G"]]=="cal"])))
            if best is None or key>best:best=key;teacher=s.astype("f")
    # Eight graph ablations: no contextual path vs bounded contextual graph;
    # one inserted phone vs ordered 1..3; LR and nonlinear.
    for method in ("lr","hgb"):
        for tag,mask,cs in (("single",single,np.r_[0,3:len(cols)]),("single_context",single,cols),("multi",allmask,np.r_[0,3:len(cols)]),("multi_context",allmask,cols)):
            add("graph_"+tag+"_"+method,mask,cs,method)
    # Six configurations for each specialist, different phonological,
    # acoustic/context or hard-negative evidence.
    for typ in ("sub","del","ins"):
        mask=K==typ
        for method in ("lr","hgb"):
            add(typ+"_acoustic_"+method,mask,np.r_[0:12,12+ATTR.shape[1]+5*41+2*ATTR.shape[1]:len(cols)],method,typ)
            add(typ+"_full_"+method,mask,cols,method,typ)
            add(typ+"_hard_"+method,mask,cols,method,typ,hard if typ!="del" else wrong)
    # Six actual audio/text embedding heads: two widths x three weightings.
    for method in ("joint64","joint96"):
        for tag,ww in (("plain",None),("clean",hard),("wrong",wrong)):
            add("joint_"+method+"_"+tag,allmask,cols,method,weight=ww)
    assert len(results)==32
    # Private local bank for two-way teacher transfer; not uploaded.
    import pickle
    if teacher is not None:
        with open(Path(root)/("tri_"+name+".pkl"),"wb") as f:pickle.dump((b,teacher),f,protocol=5)
    return dict(support=support,comparisons=results,completed=sum(r["status"]=="completed" for r in results),release_approved=False)
def transfer(root):
    import pickle
    fs=[Path(root)/("tri_"+k+".pkl") for k in ("xlsr","hubert")]
    if not all(f.exists() for f in fs):return [dict(arm="transfer",status="blocked_missing_bank",release_approved=False)]
    with fs[0].open("rb") as f:a,pa=pickle.load(f)
    with fs[1].open("rb") as f:b,pb=pickle.load(f)
    assert a["rows"]==b["rows"] or all(x[:4]==y[:4] for x,y in zip(a["rows"],b["rows"])) and len(a["rows"])==len(b["rows"])
    out=[]
    for name,student,teacher,prob in (("hubert_to_xlsr",a,b,pb),("xlsr_to_hubert",b,a,pa)):
        m={(int(g),t):float(s) for g,t,s in zip(teacher["G"],teacher["A"],prob)}
        v=np.asarray([m.get((int(g),t),np.nan) for g,t in zip(student["G"],student["A"])],dtype="f");y=student["Y"].astype("f")
        for alpha in (.25,.5):
            soft=np.where(np.isfinite(v),(1-alpha)*y+alpha*v,y).astype("f");mask=np.ones(len(y),bool)
            s=fit_predict(student,mask,np.arange(student["X"].shape[1]),"joint64",soft=soft)
            r=evaluate_arm(student,"transfer_"+name+"_"+str(alpha),mask,s,"all") if s is not None else dict(arm=name,status="insufficient_fit",release_approved=False)
            r["matched_teacher_candidates"]=int(np.isfinite(v).sum());out.append(r)
    return out
def selftest():
    graph_selftest()
