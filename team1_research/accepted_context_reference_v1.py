"""Context-conditioned acoustic reference norms from human-accepted speech.
Same official 5000-record corpus, separate reference speakers and detector-fit
speakers. Fit only reference statistics; held cal/dev scores do not update bank.
No exact edit identity claimed; no weights, speaker IDs or audio exported."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np,torch
from sklearn.ensemble import HistGradientBoostingClassifier
from transformers import AutoFeatureExtractor,AutoModelForCTC
from huggingface_hub import snapshot_download
from expert_vote_training_v2 import data,posterior,MODEL,REV,PHONE,PID,norm,choose,emit
from expert_vote_acceptance_audit_v1 import evaluate
from learner_boundary_experts import acoustic
def selftest():
    assert context_keys(1,2,3)==[(1,2,3),(1,2,-1),(1,-1,3),(1,-1,-1)]
    assert context_keys(1,-1,-1)[-1]==(1,-1,-1)
    x=np.ones((20,3),dtype="f");med,sd=robust(x)
    assert np.all(med==1) and np.all(sd>=.05)
    emit("REFERENCE_SELFTEST",passed=True)
def context_keys(e,l,r):
    return list(dict.fromkeys([(e,l,r),(e,l,-1),(e,-1,r),(e,-1,-1)]))
def robust(x):
    med=np.median(x,axis=0)
    sd=np.maximum(1.4826*np.median(np.abs(x-med),axis=0),.05)
    return med.astype("f"),sd.astype("f")
def collect(records):
    torch.set_num_threads(2)
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
    model=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    v=json.load(open(folder+"/vocab.json"));ids={norm(k):j for k,j in v.items() if norm(k) in PID};assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]);blank=model.config.pad_token_id
    stride=1;rf=1
    for k,s in zip(model.config.conv_kernel,model.config.conv_stride):rf+=(k-1)*stride;stride*=s
    rows=[];audit=collections.Counter()
    for n,((part,sp,ref,y,avg),x) in enumerate(records):
        good=np.isfinite(y).all(1);f=None
        if x is not None:
            with torch.inference_mode():
                lp=model(ex(x,sampling_rate=16000,return_tensors="pt").input_values).logits[0].float().log_softmax(-1).numpy()
            w=posterior(lp,tid[ref],blank)
            if w is not None:
                frames=(np.arange(len(lp))*stride+(rf-1)/2)/16000
                f=[]
                for i in range(len(ref)):
                    a=w[i];dur=float(a.sum())
                    if dur<.1:f.append(None);continue
                    wn=a/dur;cdf=np.cumsum(wn)
                    lo=max(0.,float(frames[min(len(frames)-1,np.searchsorted(cdf,.1))])-.01)
                    hi=min(len(x)/16000,float(frames[min(len(frames)-1,np.searchsorted(cdf,.9))])+.01)
                    if not .015<=hi-lo<=1.5:f.append(None);continue
                    ac=acoustic(x,lo,hi)
                    prob=wn@np.exp(lp)
                    e=int(ref[i]);left=int(ref[i-1]) if i else -1;right=int(ref[i+1]) if i+1<len(ref) else -1
                    rival=max(float(prob[j]) for j in tid if j!=tid[e])
                    logmargin=np.log(max(rival,1e-12))-np.log(max(float(prob[tid[e]]),1e-12))
                    physical=np.r_[ac,np.log(max(dur,.001)),float(prob[blank]),logmargin].astype("f")
                    base=np.r_[physical,prob[tid],np.eye(39,dtype="f")[e]].astype("f")
                    f.append((physical,base) if np.isfinite(base).all() else None)
            else:audit[part+"_alignment_fail"]+=1
        else:audit[part+"_audio_missing"]+=1
        for i in np.flatnonzero(good):
            e=int(ref[i]);left=int(ref[i-1]) if i else -1;right=int(ref[i+1]) if i+1<len(ref) else -1
            rows.append((part,sp,e,left,right,y[i],f[i] if f is not None else None))
        if (n+1)%500==0:emit("REFERENCE_PROGRESS",records=n+1,total=len(records),slots=len(rows))
    assert len(rows)==94445
    emit("REFERENCE_FEATURES",slots=len(rows),covered=sum(r[6] is not None for r in rows),audit=dict(audit))
    return rows
def train(rows):
    S=np.array([r[1] for r in rows]);part=np.array([r[0] for r in rows]);E=np.array([r[2] for r in rows])
    y=np.stack([r[5] for r in rows]);bad=np.rint(y[:,0]*5).astype(int);clean=bad==0;accent=clean&(y[:,1]>0);event=bad>=3
    fit_sp=sorted(set(S[part=="fit"]),key=lambda s:hashlib.sha256(("reference:"+s).encode()).hexdigest())
    bank_sp=set(fit_sp[:31]);fit_sp=set(fit_sp[31:])
    assert len(bank_sp)==31 and len(fit_sp)==63 and not(bank_sp&fit_sp)
    assert not ((bank_sp|fit_sp)&set(S[part!="fit"]))
    bank=np.flatnonzero((part=="fit")&np.isin(S,list(bank_sp)))
    fit=np.flatnonzero((part=="fit")&np.isin(S,list(fit_sp)))
    cal=np.flatnonzero(part=="cal");dev=np.flatnonzero(part=="dev")
    valid=np.array([r[6] is not None for r in rows]);fit=fit[valid[fit]]
    refs={}
    for name,allowed in (("unaccented",clean&~accent),("accepted",clean)):
        acc=collections.defaultdict(list)
        for i in bank[valid[bank]&allowed[bank]]:
            r=rows[i]
            for key in context_keys(*r[2:5]):acc[key].append(i)
        stats={}
        for key,ix in acc.items():
            if len(ix)>=20 and len(set(S[ix]))>=4:
                stats[key]=(*robust(np.stack([rows[i][6][0] for i in ix])),len(ix))
        refs[name]=stats
        emit("REFERENCE_BANK",name=name,speakers=len(bank_sp),slots=int((valid[bank]&allowed[bank]).sum()),supported_keys=len(stats))
    ix=np.flatnonzero(valid);base=np.stack([rows[i][6][1] for i in ix])
    loc=np.full(len(rows),-1);loc[ix]=np.arange(len(ix))
    assert len(fit)>1000 and event[fit].sum()>=100
    extra={}
    for name,stats in refs.items():
        z=[];levels=collections.Counter()
        for i in ix:
            r=rows[i];v=r[6][0]
            found=next(((j,stats[key]) for j,key in enumerate(context_keys(*r[2:5])) if key in stats),None)
            if found is None:feat=np.zeros(len(v)+3,dtype="f");levels["missing"]+=1
            else:
                j,(med,sd,n)=found
                d=np.clip((v-med)/sd,-12,12)
                feat=np.r_[d,float(np.mean(np.abs(d))),np.log1p(n),1.].astype("f");levels[str(j)]+=1
            z.append(feat)
        extra[name]=np.stack(z);emit("REFERENCE_COVERAGE",name=name,levels=dict(levels))
    for arm,X in (("pooled_control",base),("unaccented_context",np.c_[base,extra["unaccented"]]),("accepted_context",np.c_[base,extra["accepted"]])):
        model=HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=15,l2_regularization=8,random_state=762)
        model.fit(X[loc[fit]],event[fit],sample_weight=np.where(event[fit],4.,np.where(accent[fit],2.,1.)))
        q=np.full(len(rows),-np.inf);q[ix]=model.predict_proba(X)[:,1]
        strict,front=choose(y[cal],q[cal])
        report={"arm":arm,"strict_threshold":strict,"frontier_threshold":front,"release_eligible":False}
        for name,p in (("cal",cal),("dev",dev)):
            for pol,t in (("strict",strict),("frontier",front)):
                report[name+"_"+pol]=evaluate(y[p],q[p],S[p],E[p],t,bootstrap=500)
        emit("REFERENCE_RESULT",arm=arm,cal_frontier=report["cal_frontier"]["total"],dev_frontier=report["dev_frontier"]["total"],dev_strict=report["dev_strict"]["total"],intervals=report["dev_frontier"]["cluster_intervals"],release_eligible=False)
        yield report
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();selftest();a.work.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    rows=collect(data(a.work));reports=list(train(rows))
    (a.out/"reference_summary.json").write_text(json.dumps(dict(reports=reports,release_eligible=False,scope="94 fit speakers split into 31 reference / 63 detector, 31 cal, 125 reused dev; human majority error only"),allow_nan=False))
    emit("REFERENCE_TERMINAL",arms=len(reports),release_eligible=False)
if __name__=="__main__":main()
