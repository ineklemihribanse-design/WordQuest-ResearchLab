"""Public research pilot using public L2-ARCTIC data (CC BY-NC 4.0).
No application source, user audio, per-speaker predictions or trained weights exported.
Zhao et al., https://psi.engr.tamu.edu/l2-arctic-corpus/
Compare identity on expert and automatic windows; exact substitutions separately.
"""
import argparse, collections, concurrent.futures, hashlib, json, re, subprocess, time
import urllib.request, urllib.parse
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import dct
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score

PHONES="AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
IDX={p:i for i,p in enumerate(PHONES)}
GROUPS="ABA SKA YBAA ZHAA;BWC LXC NCC TXHC;ASI RRBI SVBI TNI;HJK HKK YDCK YKWK;EBVS ERMS MBMPS NJS;HQTV PNV THV TLV".split(";")
SPLIT={s:("fit","fit","cal","dev")[i] for g in GROUPS for i,s in enumerate(g.split())}
PIN="81b4ebae862d238ca58e0367d308b9787511e369"
MIRROR="https://github.com/tienanhdev1401/l2arctic_data.git"
INTERVAL=re.compile(r'intervals \[\d+\]:\s*xmin\s*=\s*([0-9.eE+-]+)\s*xmax\s*=\s*([0-9.eE+-]+)\s*text\s*=\s*"([^"]*)"')
VOWELS=set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
def norm(s):return re.sub("[012]$","",s.strip().upper())
def parse(text):
    tier=re.split(r'name\s*=\s*"phones"',text,flags=re.I)
    if len(tier)!=2:return []
    out=[]
    for lo,hi,lab in INTERVAL.findall(tier[1].split("item [",1)[0]):
        v=[x.strip().upper() for x in lab.split(",")]
        p=norm(v[0]);e=IDX.get(p,-1);y=-1;k="unknown"
        if len(v)==3 and p=="SIL" and v[2]=="A":
            k="insertion";y=IDX.get(norm(v[1]),-1)
        elif len(v)==1 and p in ("","SIL","SP","SPN"):continue
        elif len(v)==1 and e>=0:y=e;k="none"
        elif len(v)==3 and v[2]=="S" and e>=0:
            y=IDX.get(norm(v[1]),-1)
            if y>=0 and y!=e:k="substitution"
            else:y=-1
        elif len(v)==3 and v[2]=="D" and v[1]=="SIL":k="deletion"
        out.append((p,e,y,k,float(lo),float(hi)))
    return out
def selftest():
    txt='name = "phones"\n'
    for i,lab in enumerate(["TH,T,s","sil,AH,a","D,sil,d","AX","DH,D*,s","IY1","sil"]):
        txt+=f'intervals [{i+1}]:\n xmin = {i/10}\n xmax = {(i+1)/10}\n text = "{lab}"\n'
    r=parse(txt)
    assert [x[3] for x in r]==["substitution","insertion","deletion","unknown","unknown","none"]
    assert r[0][2]==IDX["T"] and r[3][1]==-1
    assert acoustic(np.zeros(16000),.1,.2).shape==(51,)
    print("label and feature checks passed",flush=True)
def acquire(root,count):
    repo=root/"tree";repo.mkdir()
    subprocess.run(["git","init","-q",str(repo)],check=True)
    subprocess.run(["git","-C",str(repo),"fetch","--depth=1","--filter=blob:none",MIRROR,PIN],check=True,timeout=300)
    assert subprocess.check_output(["git","-C",str(repo),"rev-parse","FETCH_HEAD"],text=True).strip()==PIN
    paths=set(subprocess.check_output(["git","-C",str(repo),"ls-tree","-r","--name-only","FETCH_HEAD"],text=True).splitlines())
    selected=[]
    for sp in sorted(SPLIT):
        candidates=[]
        for q in sorted(paths):
            p=Path(q)
            if p.suffix.lower()!=".textgrid" or p.parent.name!="annotation" or p.parent.parent.name!=sp:continue
            a=str(p.parent.parent/"textgrid"/p.name);w=str(p.parent.parent/"wav"/(p.stem+".wav"))
            if a in paths and w in paths:candidates.append((q,a,w,sp))
        candidates.sort(key=lambda r:hashlib.sha256(("public-boundary-v1:"+r[0]).encode()).digest())
        if not candidates:raise ValueError("missing public corpus pairs")
        selected+=candidates if count==0 else candidates[:count]
    print("FULL_MANIFEST",json.dumps({"pairs":len(selected),"speakers":len(SPLIT),"cap":count,"revision":PIN}),flush=True)
    base="https://raw.githubusercontent.com/tienanhdev1401/l2arctic_data/"+PIN+"/"
    def download(p):
        dst=root/"data"/p;dst.parent.mkdir(parents=True,exist_ok=True)
        for retry in range(3):
            try:
                with urllib.request.urlopen(base+urllib.parse.quote(p),timeout=45) as r:b=r.read(5_000_001)
                if not 0<len(b)<=5_000_000:raise ValueError("file too large")
                dst.write_bytes(b);return
            except Exception:
                if retry==2:raise
                time.sleep(retry+1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(download,[p for q in selected for p in q[:3]]))
    return [(root/"data"/g,root/"data"/a,root/"data"/w,sp) for g,a,w,sp in selected]
