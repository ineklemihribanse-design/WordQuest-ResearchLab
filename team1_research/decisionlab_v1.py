"""DecisionLab v1: same-acoustic-model score ablation and directional specialist audit.
Public L2-ARCTIC CC BY-NC 4.0 research, reused development speakers.
Only aggregate reports. No model weights, recordings, or row scores leave runner.
Train speakers -> OOF evidence -> meta training; calibration speakers -> threshold;
development speakers -> evaluation only. No production activation.
"""
import argparse,collections,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import softmax,expit,logsumexp
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
from b_subregion_rival import collect,Net,ATTR
from learner_boundary_experts import PHONES,IDX
DIRECTIONS=[("AE","EH"),("EH","AE"),("D","T"),("T","D")]
def emit(tag,**obj):
    print(tag,json.dumps(obj,allow_nan=False),flush=True)
def prep(X,f):
    p=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True),StandardScaler())
    p.fit(X[f]);return p
def train(X,E,Y,f,epochs):
    sc=prep(X,f);xf=sc.transform(X[f]).clip(-10,10).astype("f")
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Net(xf.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    attr=torch.tensor(ATTR,dtype=torch.float32)
    for ep in range(epochs):
        net.train();losses=[]
        for st in np.array_split(rng.permutation(len(f)),int(np.ceil(len(f)/256))):
            e=torch.from_numpy(E[f[st]]).long();y=torch.from_numpy(Y[f[st]]).long()
            q,h,det,a,v=net(torch.from_numpy(xf[st]),e);err=(e!=y).float()
            w=torch.where(err>0,2.,1.+2*det.detach().sigmoid()**2)
            loss=F.cross_entropy(h,y)+.4*F.cross_entropy(q,y)+(w*F.binary_cross_entropy_with_logits(det,err,reduction="none")).mean()+.35*F.binary_cross_entropy_with_logits(a,attr[y])
            er=e!=y;idx=torch.arange(len(e))
            if er.any():loss=loss+.4*F.relu(1.+h[idx,e]-h[idx,y])[er].mean()
            clean=~er
            if clean.any():
                alt=h.clone();alt[idx,e]=-100
                loss=loss+.3*F.relu(.7+alt.max(1).values-h[idx,e])[clean].mean()
            sim=v@v.T;pos=(y[:,None]==y[None,:])&~torch.eye(len(y),dtype=torch.bool)
            neg=(e[:,None]==e[None,:])&(y[:,None]!=y[None,:])
            if pos.any():loss=loss+.1*(1-sim[pos]).mean()
            if neg.any():loss=loss+.15*F.relu(sim[neg]-.2).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step();losses.append(float(loss.detach()))
        emit("DECISION_BASE_EPOCH",epoch=ep+1,fit_positions=len(f),loss=float(np.mean(losses)))
    return sc,net
def evidence(model,X,E,i):
    sc,net=model;net.eval();xx=sc.transform(X[i]).clip(-10,10).astype("f");out=[]
    with torch.inference_mode():
        for st in range(0,len(i),1024):
            q,h,d,a,v=net(torch.from_numpy(xx[st:st+1024]),torch.from_numpy(E[i[st:st+1024]]).long())
            out.append(np.c_[q.numpy(),h.numpy(),d.numpy()])
    return np.concatenate(out)
def scores(Z,e,temperature=1.):
    q,h,det=Z[:,:39],Z[:,39:78],Z[:,78]
    ii=np.arange(len(e));p=softmax(h,axis=1);masked=h.copy();masked[ii,e]=-np.inf
    alt=masked.argmax(1);conditional=softmax(masked,axis=1);pc=p[ii,alt];pe=p[ii,e]
    diff=h[ii,alt]-h[ii,e];runner=np.partition(masked,-2,axis=1)[:,-2]
    pt=softmax(h/temperature,axis=1);dt=expit(det);ptalt=pt[ii,alt]
    arms=dict(product=pc*dt,alternative=pc,conditional_product=conditional[ii,alt]*dt,
              logit_margin=expit(diff),binary_error=dt,noncanonical_mass=1-pe,
              margin_times_detection=expit(diff)*dt,temperature_product=ptalt*dt)
    # Meta evidence uses canonical vs alternative, independent head and missing feature counts.
    M=np.c_[pc,pe,conditional[ii,alt],det,diff,h[ii,alt]-runner,
            logsumexp(masked,axis=1)-h[ii,e],q[ii,alt]-q[ii,e],
            softmax(q,axis=1)[ii,e],softmax(q,axis=1)[ii,alt],
            np.eye(39)[e],np.eye(39)[alt]]
    return arms,alt,M,p,dt,diff,h
def measure(score,pred,E,Y,S,t,expected=None,rival=None):
    if expected is not None:
        elig=E==expected;score,pred,E,Y,S=[z[elig] for z in (score,pred,E,Y,S)]
        truth=Y==rival;alert=(score>=t)&(pred==rival)
    else:
        truth=E!=Y;alert=score>=t
    exact=truth&(pred==Y);hit=alert&exact;tp=int(hit.sum());fp=int(alert.sum())-tp;fn=int(truth.sum())-tp
    clean=E==Y;other=(~truth)&~clean
    return dict(tp=tp,fp=fp,fn=fn,alerts=tp+fp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/max(1,tp+fn),
                clean_far=float((alert&clean).sum()/max(1,clean.sum())),other_error_fp=int((alert&other).sum()),
                clean=int(clean.sum()),events=int(truth.sum()),true_speakers=len(set(S[hit])))
def thresholds(score,pred,E,Y,S,k=None,j=None):
    eligible=np.ones(len(E),bool) if k is None else ((E==k)&(pred==j))
    a=score[eligible];best=None;front=None
    if not len(a):return best,front
    ts=np.unique(np.r_[np.linspace(0,1,101),np.quantile(a,np.linspace(0,1,301))])
    for t in ts:
        m=measure(score,pred,E,Y,S,t,k,j);n=m["alerts"]
        if n and m["clean_far"]<=.002 and (front is None or (m["tp"],-m["fp"])>(front[1]["tp"],-front[1]["fp"])):front=(float(t),m)
        if n<20 or m["true_speakers"]<3 or m["precision"]<.95 or m["clean_far"]>=.01:continue
        p=m["precision"];lo=(p+1.96**2/(2*n)-1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n)))/(1+1.96**2/n)
        if lo>=.8 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
    return best,front
def boot(score,pred,E,Y,S,t,k,j):
    # Cluster bootstrap descriptive only; six held speakers is too small for guarantees.
    rng=np.random.default_rng(762);speakers=np.unique(S);vals=[]
    for _ in range(500):
        ix=np.concatenate([np.flatnonzero(S==s) for s in rng.choice(speakers,len(speakers),replace=True)])
        m=measure(score[ix],pred[ix],E[ix],Y[ix],S[ix],t,k,j)
        if m["precision"] is not None:vals.append([m["precision"],m["recall"],m["clean_far"]])
    return dict(intervals=np.quantile(vals,[.025,.975],axis=0).tolist() if vals else None,defined_replicates=len(vals),total_replicates=500,fields=["precision","recall","clean_far"])
def evaluate(name,cs,cp,ds,dp,E,Y,S,c,d,k=None,j=None,interval=False):
    args=(E[c],Y[c],S[c]);dev=(E[d],Y[d],S[d]);gate,front=thresholds(cs,cp,*args,k,j)
    t=gate[0] if gate else np.inf
    scope=np.ones(len(d),bool) if k is None else E[d]==k
    truth=(E[d]!=Y[d]) if k is None else (Y[d]==j)
    actual=truth&(dp==Y[d]);rank=ds.copy()
    if k is not None:rank=np.where(dp==j,rank,-1.)
    emit("DECISION_RESULT",arm=name,direction="all" if k is None else PHONES[k]+"->"+PHONES[j],
         threshold=gate[0] if gate else None,calibration=gate[1] if gate else None,development=measure(ds,dp,*dev,t,k,j),
         frontier_threshold=front[0] if front else None,frontier_calibration=front[1] if front else None,
         frontier_development=measure(ds,dp,*dev,front[0],k,j) if front else None,
         exact_ap=float(average_precision_score(actual[scope],rank[scope])) if actual[scope].any() else None,
         detection_ap=float(average_precision_score(truth[scope],rank[scope])) if truth[scope].any() else None,
         frontier_cluster_bootstrap=boot(ds,dp,*dev,front[0],k,j) if front and interval else None,release_approved=False)
    return front
def selftest():
    z=np.zeros((3,79));z[:,39]=4.;z[:,40]=2.;z[:,78]=0.
    e=np.array([0,0,1]);a,p,m,raw,dt,diff,h=scores(z,e)
    assert p.tolist()==[1,1,0] and np.all(a["conditional_product"]>=a["product"])
    assert diff[0]<0 and diff[2]>0
    y=np.array([1,0,0]);s=np.array(["a","b","c"])
    r=measure(np.array([.9,.9,.9]),p,e,y,s,.5,0,1)
    assert (r["tp"],r["fp"],r["fn"],r["clean_far"])==(1,1,0,1.)
    assert measure(np.zeros(3),p,e,y,s,np.inf)["alerts"]==0
    emit("DECISION_SELFTEST",status="passed")
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--epochs",type=int,default=12);a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);selftest()
    bank,(f,c,d)=collect(a.work);E,Y,S,X=[bank[k] for k in ("E","Y","S","X")]
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    oof=np.empty((len(f),79));seen=np.zeros(len(f),int)
    for tr,va in GroupKFold(n_splits=3).split(f,groups=S[f]):
        assert not set(S[f[tr]])&set(S[f[va]])
        oof[va]=evidence(train(X,E,Y,f[tr],a.epochs),X,E,f[va]);seen[va]+=1
    assert (seen==1).all() and np.isfinite(oof).all()
    final=train(X,E,Y,f,a.epochs);held=evidence(final,X,E,np.r_[c,d]);assert np.isfinite(held).all()
    # Temperature selected exclusively on OOF fit evidence, not held development.
    fun=lambda v:log_loss(Y[f],softmax(oof[:,39:78]/np.exp(v),axis=1),labels=np.arange(39))
    temp=float(np.exp(minimize_scalar(fun,bounds=(-2,2),method="bounded").x))
    fitarms,fpred,Fm,*_=scores(oof,E[f],temp)
    arms,alt,M,prob,dt,diff,h=scores(held,E[np.r_[c,d]],temp)
    emit("DECISION_CALIBRATION",temperature=temp,fit_oof_nll_before=float(fun(0)),fit_oof_nll_after=float(fun(np.log(temp))),fit_speakers=len(set(S[f])),cal_speakers=len(set(S[c])),dev_speakers=len(set(S[d])))
    truth=(E[f]!=Y[f])&(fpred==Y[f])
    for name,model in [("learned_logistic",make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=300))),
                       ("learned_hgb",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762))]:
        model.fit(Fm,truth);arms[name]=model.predict_proba(M)[:,1]
    cp,dp=np.split(alt,[len(c)]);ci=np.arange(len(c));di=np.arange(len(c),len(c)+len(d))
    for name,v in arms.items():
        cs,ds=np.split(v,[len(c)])
        evaluate(name,cs,cp,ds,dp,E,Y,S,c,d)
        for a,b in DIRECTIONS:
            k,j=IDX[a],IDX[b]
            evaluate(name,cs,cp,ds,dp,E,Y,S,c,d,k,j,name in ("product","learned_logistic","conditional_product"))
    # Report old global operating point and mutually exclusive stage failures.
    cs,ds=np.split(arms["product"],[len(c)])
    gate,front=thresholds(cs,cp,E[c],Y[c],S[c]);t=front[0] if front else np.inf
    for a,b in DIRECTIONS:
        k,j=IDX[a],IDX[b];truth=(E[d]==k)&(Y[d]==j);match=truth&(dp==j)
        beats=match&(diff[di]>0);passes=match&(ds>=t)
        def quant(v,mask):
            return np.quantile(v[mask],[.1,.5,.9]).tolist() if mask.any() else None
        emit("DECISION_FUNNEL",direction=a+"->"+b,events=int(truth.sum()),correct_masked_top1=int(match.sum()),
             correct_unmasked_top1=int((truth&(h[di].argmax(1)==j)).sum()),candidate_beats_canonical=int(beats.sum()),
             correct_global_frontier=int(passes.sum()),lost_candidate=int((truth&~match).sum()),
             lost_after_candidate=int((match&~passes).sum()),canonical_higher_among_matched=int((match&~beats).sum()),
             matched_alternative_quantiles=quant(prob[di,j],match),matched_canonical_quantiles=quant(prob[di,k],match),
             matched_detector_quantiles=quant(dt[di],match),matched_product_quantiles=quant(ds,match),
             clean_product_quantiles=quant(ds,(E[d]==k)&(Y[d]==k)),global_frontier_threshold=front[0] if front else None)
    # Directional expert is trained against ALL alternative errors as well as clean.
    # No forced two-way classification, no target-label leakage.
    for a,b in DIRECTIONS:
        k,j=IDX[a],IDX[b];ff=f[E[f]==k];sel=E[f]==k
        y=np.where(Y[ff]==k,0,np.where(Y[ff]==j,1,2))
        if min(np.bincount(y,minlength=3))<8:
            emit("DECISION_EXPERT_BLOCKED",direction=a+"->"+b,reason="insufficient_fit_support");continue
        cc=E[c]==k;dd=E[d]==k
        for name,model in [("expert_lr",make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.2,max_iter=300))),
                           ("expert_hgb",HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=9,l2_regularization=5,random_state=762))]:
            model.fit(X[ff],y);pp=model.predict_proba(X[np.r_[c,d]])[:,list(model.classes_).index(1)]
            cs,ds=np.split(pp,[len(c)])
            evaluate(name,cs,np.full(len(c),j),ds,np.full(len(d),j),E,Y,S,c,d,k,j,True)
    emit("DECISION_STATUS",status="DEVELOPMENT_ONLY",release_approved=False,limitation="reused L2 speakers, substitution only; no independent final test; descriptive bootstrap")
if __name__=="__main__":main()
