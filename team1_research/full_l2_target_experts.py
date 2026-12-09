"""Scale public L2-ARCTIC learner supervision from pilots to all matched annotations.
NC research only; no record-level data, model weights, or features exported.
Existing speaker partition retained. Full development is NOT a sealed test.
"""
import argparse,collections,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import parselmouth
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from learner_boundary_experts import PIN,MIRROR,SPLIT,PHONES,parse
from physical_multiscale import all_features,predict

def sha_file(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def tree(root):
    repo=root/"tree";repo.mkdir()
    subprocess.run(["git","init","-q",str(repo)],check=True)
    def git(*a,**kw):return subprocess.run(["git","-C",str(repo),*a],check=True,**kw)
    git("remote","add","origin",MIRROR)
    git("config","remote.origin.promisor","true")
    git("config","remote.origin.partialclonefilter","blob:none")
    git("fetch","--depth=1","--filter=blob:none","origin",PIN,timeout=600)
    assert subprocess.check_output(["git","-C",str(repo),"rev-parse","FETCH_HEAD"],text=True).strip()==PIN
    paths=set(subprocess.check_output(["git","-C",str(repo),"ls-tree","-r","--name-only","FETCH_HEAD"],text=True).splitlines())
    by=collections.defaultdict(list);audit=collections.Counter()
    for p in sorted(paths):
        q=Path(p);sp=q.parent.parent.name
        if q.suffix.lower()!=".textgrid" or q.parent.name!="annotation" or sp not in SPLIT:continue
        audit["all_annotation_files"]+=1
        a=str(q.parent.parent/"textgrid"/q.name);w=str(q.parent.parent/"wav"/(q.stem+".wav"))
        if a in paths and w in paths:by[sp].append((p,a,w));audit["paired_files"]+=1
        else:audit["missing_pair"]+=1
    assert set(by)==set(SPLIT) and audit["paired_files"]>3000
    print("SCALE_INVENTORY",json.dumps(dict(audit,speakers=len(by))),flush=True)
    git("config","core.sparseCheckout","true");git("config","core.sparseCheckoutCone","false")
    info=repo/".git/info";info.mkdir(exist_ok=True)
    first=True
    for sp in sorted(by):
        needed=sorted({"/"+p for t in by[sp] for p in t})
        pat="\n".join(needed)+"\n"
        if first:
            (info/"sparse-checkout").write_text(pat)
            git("checkout","--detach","FETCH_HEAD",timeout=600,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            first=False
        else:
            git("sparse-checkout","set","--no-cone","--stdin",input=pat,text=True,timeout=600,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        yield sp,[(repo/g,repo/a,repo/w) for g,a,w in by[sp]]
def collect(root):
    files=[];seen={};audit=collections.Counter()
    for sp,clips in tree(root):
        E=[];Y=[];G=[];A=[];H=[]
        for g,a,w in clips:
            audit["attempted"]+=1
            assert g.is_file() and a.is_file() and w.is_file()
            digest=sha_file(w)
            if digest in seen:
                if seen[digest]!=sp:raise ValueError("audio hash collision across speaker groups")
                audit["same_speaker_duplicate"]+=1;continue
            seen[digest]=sp
            gold=parse(g.read_text(encoding="utf-8-sig"));auto=parse(a.read_text(encoding="utf-8-sig"))
            audit.update("label_"+r[3] for r in gold)
            gold=[r for r in gold if r[3]!="insertion"]
            if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:audit["sequence_mismatch"]+=1;continue
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:audit["audio_invalid"]+=1;continue
            x=x.astype("f")/32768
            if sr!=16000:x=resample_poly(x,16000,sr)
            dur=len(x)/16000
            if not .5<=dur<=15 or not np.isfinite(x).all():audit["duration_invalid"]+=1;continue
            snd=parselmouth.Sound(x,sampling_frequency=16000)
            pitch=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
            fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
            used=0
            for r,t in zip(gold,auto):
                _,e,y,k,lo,hi=r;al,ah=t[4:]
                if e<0 or y<0 or k not in ("none","substitution"):continue
                if not(0<=lo<hi<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(hi-lo,ah-al)>=.02):audit["bad_bounds"]+=1;continue
                gv=all_features(x,lo,min(hi,dur),pitch,fm);av=all_features(x,al,min(ah,dur),pitch,fm)
                E.append(e);Y.append(y);G.append(gv);A.append(av);H.append(digest);used+=1
            if used:audit["usable_clips"]+=1
        assert E
        p=root/f"features-{len(files):02d}.npz"
        np.savez(p,E=np.array(E,dtype=np.int16),Y=np.array(Y,dtype=np.int16),G=np.stack(G).astype("f"),A=np.stack(A).astype("f"),S=np.full(len(E),sp),H=np.asarray(H))
        files.append(p)
        print("SCALE_PROGRESS",json.dumps(dict(speaker_shards=len(files),attempted=audit["attempted"],usable_clips=audit["usable_clips"],new_positions=len(E))),flush=True)
    assert len(files)==24
    data=[]
    for p in files:
        with np.load(p,allow_pickle=False) as z:data.append({k:z[k] for k in z.files})
    d={k:np.concatenate([z[k] for z in data]) for k in data[0]}
    print("SCALE_BANK",json.dumps(dict(audit=audit,positions=len(d["E"]),known_substitutions=int((d["E"]!=d["Y"]).sum()),unique_clips=len(set(d["H"])),speaker_shards=len(files))),flush=True)
    return d
def pipe(weight=None):
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.2,max_iter=200,class_weight=weight))
def hb():
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=762)
def conditional(E,Y,S,G,A,f,t,mode):
    out=np.zeros((len(t),39));out[np.arange(len(t)),E[t]]=1.
    trained=[]
    for k in range(39):
        ix=f[E[f]==k];tx=np.flatnonzero(E[t]==k);error=Y[ix]!=k
        if not len(tx) or (~error).sum()<30 or error.sum()<10 or len(set(S[ix][error]))<3:continue
        labels,counts=np.unique(Y[ix],return_counts=True);allowed=labels[(counts>=4)|(labels==k)]
        ii=ix[np.isin(Y[ix],allowed)]
        if len(set(Y[ii]))<2:continue
        m=hb() if mode=="hgb" else pipe("balanced" if mode=="balanced" else None)
        m.fit(G[ii],Y[ii]);out[tx]=0
        out[np.ix_(tx,m.classes_)]=m.predict_proba(A[t[tx]])
        trained.append(PHONES[k])
    return out,trained
def cascade(E,Y,S,G,A,f,t):
    X=np.c_[G,np.eye(39,dtype="f")[E]];Z=np.c_[A,np.eye(39,dtype="f")[E]]
    err=Y!=E;m=hb().fit(X[f],err[f]);det=m.predict_proba(Z[t])[:,1]
    out=np.zeros((len(t),39));trained=[]
    for k in range(39):
        ix=f[(E[f]==k)&err[f]];tx=np.flatnonzero(E[t]==k)
        if len(ix)<10 or len(set(S[ix]))<3 or not len(tx):continue
        labs,counts=np.unique(Y[ix],return_counts=True);ii=ix[np.isin(Y[ix],labs[counts>=4])]
        if len(ii)<8:continue
        if len(set(Y[ii]))==1:out[tx,Y[ii][0]]=det[tx]
        else:
            m=pipe().fit(G[ii],Y[ii]);out[np.ix_(tx,m.classes_)]=m.predict_proba(A[t[tx]])*det[tx,None]
        trained.append(PHONES[k])
    return out,trained
def measure(score,pred,idx,E,Y,S,t):
    err=E[idx]!=Y[idx];a=(score>=t)&(pred!=E[idx])&(pred>=0)
    exact=a&err&(pred==Y[idx]);tp=int(exact.sum());fp=int(a.sum())-tp;fn=int(err.sum())-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,clean_far=float((a&~err).sum()/max(1,(~err).sum())),alerts=int(a.sum()),true_speakers=len(set(S[idx][exact])))
def report(name,P,E,Y,S,c,d,trained):
    idx=np.r_[c,d];pr=P.copy();pr[np.arange(len(idx)),E[idx]]=-1
    score=pr.max(1);pred=pr.argmax(1);score[score<=0]=-1
    cs,ds=np.split(score,[len(c)]);cp,dp=np.split(pred,[len(c)])
    thresholds=np.unique(np.r_[np.linspace(0,1,201),np.quantile(cs,np.linspace(.5,1,301))]);best=None;front=None
    for t in thresholds:
        if t<0:continue
        m=measure(cs,cp,c,E,Y,S,t);n=m["alerts"]
        if n and m["clean_far"]<=.002 and (front is None or m["tp"]>front[1]["tp"]):front=(float(t),m)
        if n<20 or m["true_speakers"]<3 or m["precision"]<.95 or m["clean_far"]>=.01:continue
        q=m["precision"];lo=(q+1.96**2/(2*n)-1.96*np.sqrt(q*(1-q)/n+1.96**2/(4*n*n)))/(1+1.96**2/n)
        if lo>=.8 and (best is None or m["tp"]>best[1]["tp"]):best=(float(t),m)
    print("SCALE_RESULT",json.dumps(dict(arm=name,trained_target_heads=trained,threshold=best[0] if best else None,calibration=best[1] if best else None,development=measure(ds,dp,d,E,Y,S,best[0] if best else np.inf),binary_ranking_ap=float(average_precision_score(E[d]!=Y[d],ds)),exact_candidate_ap=float(average_precision_score((E[d]!=Y[d])&(dp==Y[d]),ds)),frontier=measure(ds,dp,d,E,Y,S,front[0]) if front else None,release_approved=False)),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    D=collect(a.work);E,Y,S,G,A=[D[k] for k in ("E","Y","S","G","A")]
    part=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    assert all((E[i]!=Y[i]).sum()>=30 for i in (f,c,d))
    assert not(set(S[f])&set(S[c]) or set(S[f])&set(S[d]) or set(S[c])&set(S[d]))
    print("SCALE_SPLIT",json.dumps(dict(positions=list(map(len,(f,c,d))),errors=[int((E[i]!=Y[i]).sum()) for i in (f,c,d)],speakers=[len(set(S[i])) for i in (f,c,d)],scope="reused development cohort, exact substitutions only")),flush=True)
    t=np.r_[c,d]
    # Baseline reproduces previous OVR feature set; alternate arms condition on prompt.
    P=predict(G[f],Y[f],A[t],False)
    report("global_physical_ovr",P,E,Y,S,c,d,None)
    for mode in ("plain","balanced","hgb"):
        P,trained=conditional(E,Y,S,G,A,f,t,mode);report("target_"+mode,P,E,Y,S,c,d,trained)
    P,trained=cascade(E,Y,S,G,A,f,t);report("separate_detect_and_rank",P,E,Y,S,c,d,trained)
if __name__=="__main__":main()
