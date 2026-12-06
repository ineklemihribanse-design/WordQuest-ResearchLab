"""Inventory word-level expert agreement; no raw speech or identifiers exported.
Do not interpret missing consensus as a clean word. Insertions at word edges
are excluded because adjoining words cannot determine ownership independently."""
import argparse, collections, hashlib, json, re, sys, urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from validate_private_phoneme_manifest import edits
from reference_phones import IPA

def phone(p):
    base=re.sub(r"[012]$","",p)
    return IPA[base].replace("ɡ","g").replace("ɹ","r")

def tokens(value):
    xs=value.split() if isinstance(value,str) else value
    if not isinstance(xs,list) or not xs:raise ValueError("empty or invalid sequence")
    return [phone(x) for x in xs]

def word_consensus(reference,votes,min_votes=4):
    if not isinstance(votes,list) or len(votes)!=5:return None
    try:
        ref=tokens(reference)
        choices=[tuple(tokens(v)) for v in votes]
    except (ValueError,KeyError,TypeError):return None
    observed,n=collections.Counter(choices).most_common(1)[0]
    if n<min_votes:return None
    _,mandatory,possible=edits(ref,list(observed))
    # Boundary insertions are unscored even if the isolated word agrees.
    keep=lambda e:e[0]!="insertion" or 0<e[1]<len(ref)
    return ref, {e for e in mandatory if keep(e)}, {e for e in possible if keep(e)},n

def scan(scores,detail,spk,ages):
    report=collections.Counter()
    counts=collections.defaultdict(collections.Counter)
    speakers=collections.defaultdict(set)
    for uid,s in spk.items():
        try:
            if float(ages[s])<18:continue
            a=scores[uid]["words"];b=detail[uid]["words"]
            if len(a)!=len(b) or not a:continue
        except (KeyError,ValueError,TypeError):continue
        report["adult_utterances"]+=1
        for w,d in zip(a,b):
            try:
                if w["text"]!=d["text"] or tokens(w["phones"])!=tokens(d["ref-phones"]):
                    report["reference_mismatch"]+=1;continue
                row=word_consensus(w["phones"],d["phones"])
                if row is None:report["no_word_consensus"]+=1;continue
                ref,gold,possible,n=row
                report["consensus_words"]+=1
                report["consensus_phones"]+=len(ref)
                report["ambiguous_events"]+=len(possible-gold)
                if not gold and not possible and n==5:report["unanimous_no_scored_interior_difference_words"]+=1
                for e in gold:
                    kind=e[0];counts[kind]["events"]+=1;speakers[kind].add(s)
                    if kind=="substitution":counts[kind]["explicit_grade_support"]+=int(any(
                        m.get("index")==e[1] and phone(m.get("canonical-phone",""))==e[2] and phone(m.get("pronounced-phone",""))==e[3]
                        for m in w.get("mispronunciations",[]) if m.get("canonical-phone") and m.get("pronounced-phone") and re.sub(r"[012]$","",m["canonical-phone"]) in IPA and re.sub(r"[012]$","",m["pronounced-phone"]) in IPA))
            except (KeyError,TypeError,ValueError):report["invalid_word"]+=1
    return dict(counts=dict(report),events={k:dict(counts[k],speakers=len(speakers[k])) for k in ("substitution","deletion","insertion")})

def selftest():
    assert word_consensus("SH IH P",["SH IY P"]*4+["SH IH P"])[1]=={("substitution",1,"ɪ","i")}
    assert word_consensus("S T R",["S R"]*5)[1]=={("deletion",1,"t","")}
    assert word_consensus("S T",["S IH T"]*5)[1]=={("insertion",1,"","ɪ")}
    assert not word_consensus("S T",["IH S T"]*5)[1]
    assert word_consensus("S T",["S T"]*3+["T"]*2) is None
    assert not word_consensus("T T",["T"]*5)[1]
    print("WORD_CONSENSUS_SELFTEST_OK")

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
        print("WORD_CONSENSUS_INVENTORY",json.dumps(dict(revision=rev,results=result,release_approved=False,limitation="Word-level expert agreement, not model accuracy; no Turkish expert labels; boundary insertions and ambiguous edits excluded.")),flush=True)
