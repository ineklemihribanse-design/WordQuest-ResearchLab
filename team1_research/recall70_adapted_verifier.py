"""Recall70 matched-cohort cascade. Aggregate only, NC research.
Re-fit all scaler/PCA/detector/identity heads within speaker folds. No held
gold features, no dev threshold selection. Baseline code unchanged.
"""
import json
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
from verifier_thresholds import select_threshold
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def arrays(rs,idx):
    E=np.array([idx[r["e"]] for r in rs]);Y=np.array([idx[r["o"]] for r in rs]);S=np.array([r["sp"] for r in rs])
    valid=np.array([r["z"] is not None for r in rs])
    n=len(rs);z=next(r["z"] for r in rs if r["z"] is not None);z2=next(r["z2"] for r in rs if r["z"] is not None)
    A=np.zeros((n,len(z)),np.float32);B=np.zeros((n,len(z2)),np.float32)
    for i,r in enumerate(rs):
        if valid[i]:A[i]=r["z"];B[i]=r["z2"]
    return A,B,E,Y,S,valid
def pad(m,x):
    p=np.zeros((len(x),39),np.float32);p[:,m.classes_]=m.predict_proba(x);return p
def base_predict(A,B,E,Y,S,valid,tr,te):
    tr=tr[valid[tr]];good=valid[te];j=te[good]
    assert not set(S[tr])&set(S[te])
    eye=np.eye(39,dtype="f");err=E[tr]!=Y[tr]
    a=make_pipeline(StandardScaler(),PCA(n_components=96,random_state=762,svd_solver="randomized"))
    x=a.fit_transform(A[tr]).astype("f");v=a.transform(A[j]).astype("f")
    det=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=3.,random_state=762)
    det.fit(np.c_[x,eye[E[tr]]],err,sample_weight=np.where(err,4.,1.))
    alt=LogisticRegression(C=.1,max_iter=500).fit(np.c_[x[err],eye[E[tr][err]]],Y[tr][err])
    old=pad(alt,np.c_[v,eye[E[j]]]);old[np.arange(len(j)),E[j]]=0
    d=det.predict_proba(np.c_[v,eye[E[j]]])[:,1]
    b=make_pipeline(StandardScaler(),PCA(n_components=96,random_state=762,svd_solver="randomized"))
    x2=b.fit_transform(B[tr]).astype("f");v2=b.transform(B[j]).astype("f")
    # Independent observed identity, no expected phone input.
    obs=LogisticRegression(C=.1,max_iter=400).fit(x2,Y[tr]);identity=pad(obs,v2)
    dd=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=5.,random_state=762)
    dd.fit(np.c_[x2,eye[E[tr]]],err,sample_weight=np.where(err,3.,1.))
    d2=dd.predict_proba(np.c_[v2,eye[E[j]]])[:,1]
    # For the verifier retain both acoustic evidence sources and canonical
    # probabilities, not gold labels or speaker identifiers.
    out=np.zeros((len(te),80),np.float32)
    out[good]=np.c_[old,identity,d,d2]
    return out
def features(P,E):
    n=len(E);i=np.arange(n);p=P[:,:39];q=P[:,39:78].copy();can=q[i,E].copy();q[i,E]=0
    d=P[:,78];d2=P[:,79]
    # Fixed 5-slot old list, then up to three additional XLSR candidates.
    # Use unique alternatives, fill to eight from independent ordering.
    a=np.argsort(-p,axis=1,kind="stable");b=np.argsort(-q,axis=1,kind="stable")
    order=[]
    for j in range(n):
        k=[]
        for u in np.r_[a[j,:6],b[j]]:
            if u!=E[j] and u not in k:k.append(int(u))
            if len(k)==8:break
        order.append(k)
    order=np.asarray(order);assert order.shape==(n,8) and not (order==E[:,None]).any()
    eye=np.eye(39,dtype="f")
    z=[]
    for k in range(8):
        alt=order[:,k];z.append(np.c_[p[i,alt],q[i,alt],can,d,d2,p[i,alt]*d,q[i,alt]*d2,q[i,alt]-can,p[i,alt]-p.max(1),q[i,alt]-q.max(1),np.full(n,k),eye[E],eye[alt]])
    return order,np.stack(z,axis=1).astype("f")
def metric(score,alt,E,Y,S,t):
    event=E!=Y;alert=np.isfinite(score)&(score>=t);exact=event&(alt==Y);tp=int((alert&exact).sum());n=int(alert.sum());clean=int((alert&~event).sum())
    return dict(tp=tp,alerts=n,fp=n-tp,fn=int(event.sum())-tp,precision=tp/n if n else None,recall=tp/max(1,event.sum()),detection_recall=float((alert&event).sum()/max(1,event.sum())),clean_far=clean/max(1,int((~event).sum())),false_clean=clean,wrong_alternative=int((alert&event&~exact).sum()),true_speakers=len(set(S[alert&exact])))
def run(rows,inventory,baseline):
    results=[]
    idx={p:i for i,p in enumerate(inventory)}
    keys=("fit","calibration","development")
    data=[arrays(rows[k],idx) for k in keys]
    A,B,E,Y,S,V=[np.concatenate([p[j] for p in data],axis=0) for j in range(6)]
    f,c,d=np.split(np.arange(len(E)),np.cumsum([len(x[2]) for x in data])[:2])
    assert [len(set(S[i])) for i in (f,c,d)]==[8,4,6]
    assert [int((E[i]!=Y[i]).sum()) for i in (f,c,d)]==[1218,251,480], "old cohort mismatch"
    P=np.full((len(E),80),np.nan,np.float32)
    for j,(tr,va) in enumerate(GroupKFold(4).split(f,groups=S[f])):
        P[f[va]]=base_predict(A,B,E,Y,S,V,f[tr],f[va])
        emit("CASCADE_FOLD",fold=j+1,fit_speakers=len(set(S[f[tr]])),held_speakers=len(set(S[f[va]])))
    P[np.r_[c,d]]=base_predict(A,B,E,Y,S,V,f,np.r_[c,d])
    assert np.isfinite(P).all();order,Z=features(P,E);del A,B
    event=E!=Y;i=np.arange(len(E));target=(order==Y[:,None])&event[:,None]&V[:,None]
    old=P[:,:39].copy();old[i,E]=-1;alt=old.argmax(1);ds=P[:,78].astype("d");ds[~V]=-np.inf
    old_metric=metric(ds[d],alt[d],E[d],Y[d],S[d],.2)
    old_gold=baseline["recall70"]["development"]
    emit("CASCADE_REFERENCE",reconstructed=old_metric,original=dict(tp=old_gold["exact_true"],recall=old_gold["exact_recall"],precision=old_gold["exact_precision"],clean_far=old_gold["exact_clean_false_rate"]),same_cohort=True,exact_replication=old_metric["tp"]==old_gold["exact_true"] and old_metric["alerts"]==old_gold["exact_alerts"])
    emit("CASCADE_CEILING",**{k:dict(errors=int(event[j].sum()),old_top1=float(((alt[j]==Y[j])&event[j]&V[j]).sum()/event[j].sum()),union_top8=float(target[j].any(1).sum()/event[j].sum())) for k,j in zip(keys,(f,c,d))})
    def report(name,score,aa):
        score=score.astype("d");score[~V]=-np.inf
        truth=event&(aa==Y);out={}
        for key,pr,rr,far,obj in [("preserve70",0.,.70,1.,"precision"),("preserve60",0.,.60,1.,"precision"),("recall50",0.,.50,1.,"precision"),("far01",0.,0.,.01,"recall"),("far002",0.,0.,.002,"recall"),("strict",.95,.60,.002,"recall")]:
            t=select_threshold(score[c],truth[c],event[c],event[c].astype(int),S[c],pr,rr,far,objective=obj,wilson_min=.8 if key=="strict" else 0.)
            out[key]=None if t is None else dict(threshold=t,cal=metric(score[c],aa[c],E[c],Y[c],S[c],t),dev=metric(score[d],aa[d],E[d],Y[d],S[d],t))
        # Explicit two-stage operating point: all candidate alerts >= .2;
        # compare how many of the old true diagnoses remain, and clean alerts removed.
        t=select_threshold(np.where(ds[c]>=.2,score[c],-np.inf),truth[c],event[c],event[c].astype(int),S[c],0.,.50,1.,objective="precision")
        preserved=None
        if t is not None:
            sel=np.where(ds>=.2,score,-np.inf);oldtrue=(ds[d]>=.2)&event[d]&(alt[d]==Y[d])
            newtrue=(sel[d]>=t)&event[d]&(aa[d]==Y[d])
            preserved=dict(threshold=t,dev=metric(sel[d],aa[d],E[d],Y[d],S[d],t),old_true_retained=int((oldtrue&newtrue).sum()),old_true_lost=int((oldtrue&~newtrue).sum()),new_true_recovered=int((newtrue&~oldtrue).sum()))
        r=dict(arm="adapted_"+name,ap=float(average_precision_score(truth[d],np.where(V[d],score[d],-1e6))),policies=out,recall_first_gate=preserved,release_approved=False)
        results.append(r);emit("CASCADE_RESULT",**r)
    report("original_detector",ds,alt)
    report("original_product",ds*np.where(V,old.max(1),0),alt)
    p=P[:,:39];q=P[:,39:78];d2=P[:,79]
    report("old_alt_xlsr_agreement",P[:,78]*p[i,alt]*q[i,alt]*d2,alt)
    # Candidate scorer trained on speaker-out-of-fold predictions only.
    x=Z[f][V[f]].reshape(-1,Z.shape[-1]);y=target[f][V[f]].ravel();assert y.any()
    clean=np.repeat(~event[f][V[f]],8);raw=(P[f][V[f],78,None]*np.take_along_axis(P[f][V[f],:39],order[f][V[f]],axis=1)).ravel()
    hard=clean&(raw>=np.quantile(raw[clean],.90))
    for name,kind,weight in [("lr_plain","lr",np.ones(len(y))),("hgb_plain","hgb",np.ones(len(y))),("lr_hardclean","lr",np.where(hard,5.,1.)),("hgb_hardclean","hgb",np.where(hard,5.,1.)),("hgb_wrongalt","hgb",np.where(~clean&~y,3.,1.)),("hgb_retain","hgb",np.where(y,3.,1.))]:
        if kind=="lr":
            m=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=400));m.fit(x,y,logisticregression__sample_weight=weight)
        else:
            m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=762).fit(x,y,sample_weight=weight)
        v=m.predict_proba(Z.reshape(-1,Z.shape[-1]))[:,1].reshape(len(E),8)
        k=v.argmax(1);report(name+"_rerank",v[i,k],order[i,k])
        # Same original candidate: test rejection only, no re-diagnosis.
        k=(order==alt[:,None]).argmax(1);report(name+"_veto",v[i,k],alt)
    emit("CASCADE_TERMINAL",comparisons=15,scope="same Recall70 reused dev; matched substitutions; two external-only adapted encoders",release_approved=False)

    return results
