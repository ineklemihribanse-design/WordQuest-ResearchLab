"""Official SLR101 source intake and five-rater agreement audit.
No third-party mirror metadata exception, no audio or per-speaker exports.
First download records observed SHA-256; do not treat that as preverified pin.
Original official split is previously used development, not a new holdout."""
import argparse,collections,hashlib,json,re,tarfile,urllib.request,math
from pathlib import Path,PurePosixPath
URL="https://www.openslr.org/resources/101/speechocean762.tar.gz"
MAX=650_000_000
PHONES=set("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split())
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def download(work):
    path=work/"speechocean762.tar.gz";h=hashlib.sha256();n=0
    with urllib.request.urlopen(URL,timeout=90) as r,path.open("wb") as f:
        while True:
            b=r.read(1024*1024)
            if not b:break
            n+=len(b)
            if n>MAX:raise ValueError("archive exceeds bound")
            h.update(b);f.write(b)
    if not 400_000_000<=n<=MAX:raise ValueError("unexpected archive size")
    emit("SLR101_SOURCE",url=URL,license_source="https://www.openslr.org/101/",license="CC BY 4.0 upstream",bytes=n,observed_sha256=h.hexdigest(),preverified_sha256=False)
    return path
def index(t):
    out={}
    for m in t.getmembers():
        p=PurePosixPath(m.name)
        if p.is_absolute() or ".." in p.parts or m.issym() or m.islnk():raise ValueError("unsafe archive member")
        if m.isfile():
            if str(p) in out:raise ValueError("duplicate file")
            out[str(p)]=m
    return out
def one(idx,suffix):
    matches=[k for k in idx if k==suffix or k.endswith("/"+suffix)]
    if len(matches)!=1:raise ValueError("expected exactly one "+suffix)
    return matches[0]
def read(t,idx,key,limit=64_000_000):
    m=idx[key]
    if not 0<m.size<=limit:raise ValueError("member size")
    with t.extractfile(m) as f:b=f.read(limit+1)
    if len(b)!=m.size:raise ValueError("member length")
    return b
def norm(p):return re.sub("[012]$","",p.upper())
def tokens(s):
    return s.split() if isinstance(s,str) else list(s)
def parse_vote(text,ref):
    # Exact sequence check. [] insertion is separate, () is error or missing,
    # {} is correct accented. Unrecognized notation abstains, never invents identity.
    seq=[];ins=0
    for tok in tokens(text):
        if tok.startswith("[") and tok.endswith("]"):
            if norm(tok[1:-1]) not in PHONES:return None
            ins+=1;continue
        if tok.startswith("(") and tok.endswith(")"):p=tok[1:-1];v=0
        elif tok.startswith("{") and tok.endswith("}"):p=tok[1:-1];v=1
        else:p=tok;v=2
        p=norm(p)
        if p not in PHONES:return None
        seq.append((p,v))
    if [p for p,_ in seq]!=ref:return None
    return [v for _,v in seq],ins
def selftest():
    assert parse_vote("B (EH0) {R} [L]",["B","EH","R"])==([2,0,1],1)
    assert parse_vote("B R",["B","EH","R"]) is None
    assert parse_vote("B (X) R",["B","EH","R"]) is None
def audit(path):
    with tarfile.open(path,"r:gz") as t:
        idx=index(t)
        detail=json.loads(read(t,idx,one(idx,"scores-detail.json")).decode("utf-8-sig"))
        scores=json.loads(read(t,idx,one(idx,"scores.json")).decode("utf-8-sig"))
        split={}
        for name in ("train","test"):
            rows=read(t,idx,one(idx,name+"/utt2spk")).decode("utf-8-sig").splitlines()
            d={}
            for row in rows:
                if not row.strip():continue
                u,s=row.split()
                if u in d:raise ValueError("duplicate utterance")
                d[u]=s
            split[name]=d
        assert not set(split["train"])&set(split["test"])
        assert not set(split["train"].values())&set(split["test"].values())
        assert all(len(x)==2500 for x in split.values())
        wav={}
        for k in idx:
            if k.lower().endswith(".wav"):
                u=PurePosixPath(k).stem
                if u in wav:raise ValueError("duplicate WAV ID")
                wav[u]=k
        assert set(split["train"])|set(split["test"])<=set(wav)
        for name,d in split.items():
            c=collections.Counter();by_phone=collections.defaultdict(collections.Counter)
            for u in d:
                if u not in detail or u not in scores:c["missing_utterance"]+=1;continue
                dw=detail[u]["words"];sw=scores[u]["words"]
                if len(dw)!=len(sw):c["word_mismatch"]+=1;continue
                for a,b in zip(dw,sw):
                    ref=[norm(p) for p in tokens(a["ref-phones"])]
                    q=b.get("phones-accuracy",[]);bref=[norm(p) for p in tokens(b.get("phones",[]))]
                    if not ref or ref!=bref or len(q)!=len(ref) or not all(p in PHONES for p in ref):c["reference_mismatch"]+=1;continue
                    raw=a["phones"]
                    if not isinstance(raw,list) or len(raw)!=5:c["invalid_raters"]+=1;continue
                    votes=[parse_vote(v,ref) for v in raw]
                    if any(v is None for v in votes):c["unresolved_word"]+=1;continue
                    c["matched_words"]+=1
                    c["rater_insertion_votes"]+=sum(v[1] for v in votes)
                    for i,p in enumerate(ref):
                        vv=[v[0][i] for v in votes];bad=vv.count(0);accent=vv.count(1)
                        c["slots"]+=1;c["unanimous"]+=len(set(vv))==1;c["unanimous_error"]+=bad==5
                        c["majority_error"]+=bad>=3;c["disputed_error"]+=0<bad<5
                        c["all_acceptable"]+=bad==0;c["all_acceptable_with_accent"]+=bad==0 and accent>0
                        c["aggregate_severe"]+=float(q[i])<.5
                        c["aggregate_severe_not_unanimous"]+=float(q[i])<.5 and bad<5
                        z=by_phone[p];z["slots"]+=1;z["majority_error"]+=bad>=3;z["unanimous_error"]+=bad==5;z["disputed_error"]+=0<bad<5;z["all_acceptable"]+=bad==0
            assert c["slots"]>1000 and c["missing_utterance"]==0
            emit("SLR101_AGREEMENT",split=name,utterances=len(d),speakers=len(set(d.values())),counts=dict(c),phones=dict(by_phone),release_eligible=False)
        emit("SLR101_TERMINAL",official_split_disjoint=True,utterances=sum(map(len,split.values())),wave_count=len(wav),scope="five human raters, exact matched notation only; errors vs acceptable accents, no explicit deletion identity inferred; no independent holdout or model training yet",release_eligible=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);selftest();audit(download(a.work))
