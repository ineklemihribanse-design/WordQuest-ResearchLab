"""Audit all fit annotation metadata and enrich rare learner errors without
touching calibration/development selection. Public L2-ARCTIC CC BY-NC research.
No audio, per-record results or derived weights published.
"""
import collections, concurrent.futures, hashlib, json, subprocess, time, urllib.request, urllib.parse
from pathlib import Path
import argparse
import numpy as np
from learner_boundary_experts import PIN,MIRROR,SPLIT,PHONES,IDX,parse,collect,predict,evaluate
RARE={"F","HH","M","OY","UW","Y"}
def acquire(root):
    repo=root/"tree";repo.mkdir()
    subprocess.run(["git","init","-q",str(repo)],check=True)
    def git(*a,**kw):return subprocess.run(["git","-C",str(repo),*a],check=True,**kw)
    git("remote","add","origin",MIRROR)
    git("config","remote.origin.promisor","true")
    git("config","remote.origin.partialclonefilter","blob:none")
    git("fetch","--depth=1","--filter=blob:none","origin",PIN,timeout=300)
    assert subprocess.check_output(["git","-C",str(repo),"rev-parse","FETCH_HEAD"],text=True).strip()==PIN
    paths=set(subprocess.check_output(["git","-C",str(repo),"ls-tree","-r","--name-only","FETCH_HEAD"],text=True).splitlines())
    by=collections.defaultdict(list)
    for p in sorted(paths):
        q=Path(p);sp=q.parent.parent.name
        if q.suffix.lower()!=".textgrid" or q.parent.name!="annotation" or sp not in SPLIT:continue
        a=str(q.parent.parent/"textgrid"/q.name);w=str(q.parent.parent/"wav"/(q.stem+".wav"))
        if a in paths and w in paths:by[sp].append((p,a,w,sp))
    assert set(by)==set(SPLIT)
    for sp in by:by[sp].sort(key=lambda r:hashlib.sha256(("public-boundary-v1:"+r[0]).encode()).digest())
    # Only annotation files of fit speakers are materialized at this stage.
    dirs=sorted({str(Path(r[0]).parent) for sp in by if SPLIT[sp]=="fit" for r in by[sp]})
    git("config","core.sparseCheckout","true")
    git("config","core.sparseCheckoutCone","false")
    info=repo/".git/info";info.mkdir(exist_ok=True)
    (info/"sparse-checkout").write_text("".join("/"+d+"/*\n" for d in dirs))
    git("checkout","--detach","FETCH_HEAD",timeout=300)
    audit=collections.Counter();base=[];extra=[]
    for sp in sorted(by):
        pool=by[sp];assert len(pool)>=20
        base+=pool[:20]
        if SPLIT[sp]!="fit":continue
        scored=[]
        for i,r in enumerate(pool):
            rows=parse((repo/r[0]).read_text(encoding="utf-8-sig"))
            score=sum(z[3]=="substitution" and z[0] in RARE for z in rows)
            audit.update(z[0] for z in rows if z[3]=="substitution" and z[0] in RARE)
            if i>=20 and score:scored.append((score,i,r))
        scored.sort(key=lambda z:(-z[0],z[1]))
        extra.extend(z[2] for z in scored[:20])
    print("RARE_METADATA",json.dumps(dict(fit_annotation_count=sum(len(by[s]) for s in by if SPLIT[s]=="fit"),rare_error_counts={p:audit[p] for p in sorted(RARE)},base_clips=len(base),extra_fit_clips=len(extra))),flush=True)
    prefix="https://raw.githubusercontent.com/tienanhdev1401/l2arctic_data/"+PIN+"/"
    def dl(p):
        dst=root/"data"/p;dst.parent.mkdir(parents=True,exist_ok=True)
        for retry in range(3):
            try:
                with urllib.request.urlopen(prefix+urllib.parse.quote(p),timeout=45) as r:b=r.read(5_000_001)
                if not 0<len(b)<=5_000_000:raise ValueError("size")
                dst.write_bytes(b);return
            except Exception:
                if retry==2:raise
                time.sleep(retry+1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(dl,sorted({p for r in base+extra for p in r[:3]})))
    def local(rs):return [(root/"data"/g,root/"data"/a,root/"data"/w,s) for g,a,w,s in rs]
    return local(base),local(extra)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    base,extra=acquire(a.work)
    E,Y,S,G,A=collect(base,False)
    split=np.array([SPLIT[s] for s in S]);f,c,d=[np.flatnonzero(split==k) for k in ("fit","cal","dev")]
    n=len(Y)
    if extra:
        ee,yy,ss,gg,aa=collect_fit_only(extra)
        E=np.r_[E,ee];Y=np.r_[Y,yy];S=np.r_[S,ss];G=[np.vstack([G[0],gg[0]])];A=[np.vstack([A[0],aa[0]])]
    allfit=np.r_[f,np.arange(n,len(Y))]
    print("RARE_USABLE",json.dumps({p:dict(baseline=int(((E[f]==IDX[p])&(E[f]!=Y[f])).sum()),enriched=int(((E[allfit]==IDX[p])&(E[allfit]!=Y[allfit])).sum())) for p in sorted(RARE)}),flush=True)
    for name,fit in [("random",f),("rare_enriched",allfit)]:
        score=predict(G,A,Y,fit,np.r_[c,d])[:,0];pred=score.argmax(1)
        print("RARE_IDENTITY",json.dumps(dict(arm=name,fit_positions=len(fit),dev_identity=float((pred[len(c):]==Y[d]).mean()),rare={p:dict(errors=int(((E[d]==IDX[p])&(E[d]!=Y[d])).sum()),exact_top1=int(((E[d]==IDX[p])&(E[d]!=Y[d])&(pred[len(c):]==Y[d])).sum())) for p in sorted(RARE)})),flush=True)
        evaluate(name,score[:len(c)].max(1),pred[:len(c)],score[len(c):].max(1),pred[len(c):],E,Y,S,c,d)
def collect_fit_only(files):
    # collect() reports development-boundary summary, so use its underlying
    # fit-only extractor explicitly to avoid requesting metrics of an empty dev.
    from learner_boundary_experts import acoustic
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    rows=[]
    for g,a,w,sp in files:
        assert SPLIT[sp]=="fit"
        gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"]
        auto=parse(a.read_text(encoding="utf-8-sig"))
        if not auto or [r[0] for r in gold]!=[r[0] for r in auto]:continue
        sr,x=wavfile.read(w)
        if x.ndim!=1 or x.dtype!=np.int16:continue
        x=x.astype("f")/32768
        if sr!=16000:x=resample_poly(x,16000,sr)
        dur=len(x)/16000
        if not .5<=dur<=15:continue
        for r,t in zip(gold,auto):
            _,e,y,k,lo,hi=r;al,ah=t[4:]
            if e<0 or y<0 or k not in ("none","substitution"):continue
            if not (0<=lo<hi<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(hi-lo,ah-al)>=.02):continue
            rows.append((e,y,sp,acoustic(x,lo,min(hi,dur)),acoustic(x,al,min(ah,dur))))
    if not rows:return np.array([],int),np.array([],int),np.array([],str),[np.empty((0,51))],[np.empty((0,51))]
    return np.array([r[0] for r in rows]),np.array([r[1] for r in rows]),np.array([r[2] for r in rows]),[np.stack([r[3] for r in rows])],[np.stack([r[4] for r in rows])]
if __name__=="__main__":main()
