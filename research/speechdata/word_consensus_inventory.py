"""SpeechOcean762 documented score notation, not observed-phone transcripts.
Reference (P) means incorrect OR missing; never treat it as a deletion.
[P] is an annotated insertion, {P} an accented realization. No raw export.
Source: https://github.com/jimbozhang/speechocean762#metadata
"""
import argparse,collections,json,re,sys,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_phones import IPA

def phone(p):
    return IPA[re.sub(r"[012]$","",p)].replace("ɡ","g").replace("ɹ","r")

def tokens(value):
    v=value.split() if isinstance(value,str) else value
    if not isinstance(v,list) or not v:raise ValueError("invalid reference")
    return [phone(x) for x in v]

def parse_vote(reference,vote):
    if not isinstance(vote,str):raise ValueError("invalid expert score string")
    ref=tokens(reference);grades=[];insertions=[];pos=0
    for raw in vote.split():
        match=re.fullmatch(r"([A-Z]+[012]?|\{[A-Z]+[012]?\}|\([A-Z]+[012]?\)|\[[A-Z]+[012]?\])",raw)
        if not match:raise ValueError("unsupported notation")
        mark=raw[0];p=phone(raw[1:-1] if mark in "{([" else raw)
        if mark=="[":
            insertions.append((pos,p));continue
        if pos>=len(ref) or ref[pos]!=p:raise ValueError("reference mismatch")
        grades.append(0 if mark=="(" else 1 if mark=="{" else 2);pos+=1
    if pos!=len(ref):raise ValueError("incomplete scored reference")
    return grades,tuple(insertions)

def word_labels(w,d):
    ref=tokens(w["phones"])
    if w["text"]!=d["text"] or ref!=tokens(d["ref-phones"]):return None
    votes=d["phones"]
    if not isinstance(votes,list) or len(votes)!=5:return None
    # Retain valid scored phones even when the experts disagree.
    parsed=[]
    for vote in votes:
        try:parsed.append(parse_vote(w["phones"],vote))
        except (ValueError,TypeError,KeyError):parsed.append(None)
    valid=[x for x in parsed if x is not None]
    if len(valid)<4:return None
    clean=set();severe=set();accented=set();explicit=set();insertions=set();edge=set()
    for i,p in enumerate(ref):
        gs=[x[0][i] for x in valid]
        if len(gs)==5 and all(g==2 for g in gs):clean.add(i)
        if sum(g==0 for g in gs)>=4:severe.add(i)
        if sum(g==1 for g in gs)>=4:accented.add(i)
    # Explicit substitution identity requires consistent canonical label and
    # severe aggregated grade. Unknown and accented variants stay untyped.
    grades=w.get("phones-accuracy",[])
    for m in w.get("mispronunciations",[]):
        try:
            i=m["index"];e=phone(m["canonical-phone"]);o=phone(m["pronounced-phone"])
            if type(i) is int and 0<=i<len(ref) and len(grades)==len(ref) and float(grades[i])<.5 and ref[i]==e and o!=e:explicit.add((i,e,o))
        except (KeyError,TypeError,ValueError,IndexError):continue
    # A repeated identical insertion within a gap is ambiguous for exact
    # identity. Count only singleton patterns endorsed by >=4 experts.
    tallies=collections.Counter()
    for _,ins in valid:
        per=collections.Counter(ins)
        for event,n in per.items():
            if n==1:tallies[event]+=1
    for (gap,p),n in tallies.items():
        if n>=4:
            (insertions if 0<gap<len(ref) else edge).add((gap,p))
    return dict(ref=ref,clean=clean,severe=severe,accented=accented,explicit=explicit,insertions=insertions,edge=edge,valid_votes=len(valid))

def scan(scores,detail,spk,ages):
    report=collections.Counter();counts=collections.Counter();speakers=collections.defaultdict(set)
    for uid,s in spk.items():
        try:
            if float(ages[s])<18:continue
            a=scores[uid]["words"];b=detail[uid]["words"]
            if len(a)!=len(b) or not a:continue
        except (KeyError,ValueError,TypeError):continue
        report["adult_utterances"]+=1
        for w,d in zip(a,b):
            try:row=word_labels(w,d)
            except (KeyError,ValueError,TypeError):row=None
            if row is None:report["unparseable_word"]+=1;continue
            report["parsed_words"]+=1;report["reference_phones"]+=len(row["ref"])
            for k in ("clean","severe","accented","explicit","insertions","edge"):
                counts[k]+=len(row[k])
                if row[k]:speakers[k].add(s)
            typed={i for i,_,_ in row["explicit"]}
            untyped=row["severe"]-typed
            counts["severe_untyped"]+=len(untyped)
            if untyped:speakers["severe_untyped"].add(s)
    return dict(counts=dict(report),labels={k:dict(events=counts[k],speakers=len(speakers[k])) for k in ("clean","severe","accented","explicit","insertions","edge","severe_untyped")},exact_deletions_available=False)

def selftest():
    assert parse_vote("B EH0 R","B (EH0) {R}")==([2,0,1],())
    assert parse_vote("B EH0 R","B EH0 [L] R")==([2,2,2],((2,"l"),))
    w=dict(text="BEAR",phones="B EH0 R",**{"phones-accuracy":[2,0,2]})
    d=dict(text="BEAR",**{"ref-phones":"B EH0 R"},phones=["B (EH0) [L] R"]*4+["B EH0 R"])
    row=word_labels(w,d)
    assert row["severe"]=={1} and row["insertions"]=={(2,"l")} and row["clean"]=={0,2} and not row["explicit"]
    # Four severe votes never prove an omission.
    assert "deletions" not in row
    try:parse_vote("B EH0 R","B R")
    except ValueError:pass
    else:raise AssertionError("unmarked missing score accepted")
    print("SCORE_NOTATION_SELFTEST_OK",flush=True)

if __name__=="__main__":
    selftest()
    p=argparse.ArgumentParser();p.add_argument("--inventory",action="store_true");a=p.parse_args()
    if a.inventory:
        rev="613968e3b0b789fc33936fb5eba1973176ba7d11"
        base="https://raw.githubusercontent.com/jimbozhang/speechocean762/"+rev+"/"
        def get(path):
            with urllib.request.urlopen(base+path,timeout=45) as f:return f.read()
        def mapping(path):return dict(x.split(maxsplit=1) for x in get(path).decode().splitlines() if x.strip())
        scores=json.loads(get("resource/scores.json"));detail=json.loads(get("resource/scores-detail.json"))
        train=mapping("train/utt2spk");test=mapping("test/utt2spk")
        assert not set(train.values())&set(test.values())
        result={split:scan(scores,detail,rows,mapping(split+"/spk2age")) for split,rows in (("train",train),("test",test))}
        print("SCORE_NOTATION_INVENTORY",json.dumps(dict(revision=rev,results=result,release_approved=False,limitation="Expert scores and explicit substitution annotations; zero grade means incorrect OR missed, not exact deletion. Edge insertions separate, no Turkish labels.")),flush=True)
