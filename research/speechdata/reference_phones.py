"""Generate US English *reference proposals*, never observed-phone labels.
Dictionary alternatives remain explicit. Unknown or ambiguous references must
be reviewed before the existing dual acoustic decoder receives them.
The caller supplies a licensed local CMUdict-formatted dictionary.
"""
import argparse, collections, hashlib, json, pathlib, re, unittest, sys
from source_registry import require, valid_id
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from validate_private_phoneme_manifest import phone_list

IPA=dict(AA="ɑ",AE="æ",AH="ʌ",AO="ɔ",AW="aʊ",AY="aɪ",B="b",CH="tʃ",D="d",DH="ð",EH="ɛ",ER="ɝ",EY="eɪ",F="f",G="ɡ",HH="h",IH="ɪ",IY="i",JH="dʒ",K="k",L="l",M="m",N="n",NG="ŋ",OW="oʊ",OY="ɔɪ",P="p",R="ɹ",S="s",SH="ʃ",T="t",TH="θ",UH="ʊ",UW="u",V="v",W="w",Y="j",Z="z",ZH="ʒ")
VOWELS=set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
def convert(token):
    m=re.fullmatch(r"([A-Z]+)([012]?)",token)
    require(m is not None and m[1] in IPA,"unsupported dictionary phone")
    p,stress=m.groups()
    require((p in VOWELS)==bool(stress),"missing or unexpected stress")
    if p=="AH" and stress=="0":return "ə"
    if p=="ER" and stress=="0":return "ɚ"
    return IPA[p]
def read_dictionary(lines):
    lex=collections.defaultdict(set)
    for line in lines:
        if not line.strip() or line.startswith(";;;") or line.startswith("#"):continue
        parts=line.strip().split()
        if "#" in parts:parts=parts[:parts.index("#")]
        require(len(parts)>=2,"invalid dictionary line")
        word=re.sub(r"\(\d+\)$","",parts[0]).casefold()
        try:seq=tuple(convert(x) for x in parts[1:])
        except ValueError:continue
        lex[word].add(seq)
    return lex
def candidates(text,lex,limit=32):
    require(isinstance(text,str) and 0<len(text)<=500,"invalid text")
    normalized=text.replace("’","'").casefold()
    # Do not silently drop numbers, non-English characters or symbols.
    if re.search(r"[^a-z'\s.,!?;:\-]",normalized):return "needs_text_review",[]
    words=re.findall(r"[a-z]+(?:'[a-z]+)*",normalized)
    if not words:return "needs_text_review",[]
    seqs={()}
    for w in words:
        choices=lex.get(w)
        if not choices:return "unknown_word",[]
        if len(seqs)*len(choices)>limit:return "too_many_variants",[]
        seqs={a+b for a in seqs for b in choices}
    result=[list(x) for x in sorted(seqs) if phone_list(list(x))]
    if len(result)!=len(seqs):return "unsupported_length",[]
    return ("single_candidate" if len(result)==1 else "ambiguous_reference"),result
def propose(segments,lex,dictionary_hash):
    out=[];seen=set()
    for s in segments:
        k=s.get("segment_id")
        require(valid_id(k) and k not in seen,"duplicate or invalid segment");seen.add(k)
        require(s.get("annotation_status")=="unverified" and s.get("quality",{}).get("status")=="review","invalid segment state")
        status,variants=candidates(s["reference_text"],lex)
        out.append(dict(segment_id=k,segment_sha256=s["sha256"],accent="US",dictionary_sha256=dictionary_hash,
            status=status,reference_candidates=variants,verified=False))
    return out
def accept(proposals,reviews):
    by={r["segment_id"]:r for r in proposals};seen=set();out=[]
    require(len(by)==len(proposals),"duplicate reference proposals")
    for r in reviews:
        k=r.get("segment_id");require(k in by and k not in seen,"unknown or duplicate reference review");seen.add(k)
        p=by[k];require(r.get("segment_sha256")==p["segment_sha256"],"reference/audio mismatch")
        require(valid_id(r.get("reviewer_id")) and r.get("reviewed_reference") is True and r.get("accent")=="US","review required")
        phones=r.get("reference_phones");require(phone_list(phones),"invalid reference sequence")
        if phones not in p["reference_candidates"]:
            require(r.get("manual_reference_override") is True and valid_id(r.get("evidence_id")),"unreviewed reference override")
        out.append(dict(segment_id=k,segment_sha256=p["segment_sha256"],reference_phones=phones,accent="US",dictionary_sha256=p["dictionary_sha256"]))
    require(seen==set(by),"all segment references require explicit review")
    return out
class Tests(unittest.TestCase):
    def test_dictionary(self):
        lex=read_dictionary(["SHIP SH IH1 P","SHEEP SH IY1 P","THE DH AH0","READ R IY1 D","READ(2) R EH1 D","BIRD B ER1 D"])
        self.assertEqual(candidates("The ship.",lex),("single_candidate",[["ð","ə","ʃ","ɪ","p"]]))
        self.assertEqual(candidates("sheep",lex)[1],[["ʃ","i","p"]])
        self.assertEqual(candidates("read",lex)[0],"ambiguous_reference")
        self.assertEqual(candidates("ship 2",lex)[0],"needs_text_review")
        self.assertEqual(candidates("unknown",lex)[0],"unknown_word")
        self.assertEqual(candidates("bird",lex)[1],[["b","ɝ","d"]])
    def test_review(self):
        s=dict(segment_id="s",sha256="a"*64,reference_text="ship",annotation_status="unverified",quality={"status":"review"})
        p=propose([s],read_dictionary(["SHIP SH IH1 P"]),"b"*64)
        self.assertFalse(p[0]["verified"])
        with self.assertRaises(ValueError):accept(p,[])
        r=dict(segment_id="s",segment_sha256="a"*64,reviewer_id="human",accent="US",reviewed_reference=True,reference_phones=["ʃ","ɪ","p"])
        self.assertEqual(accept(p,[r])[0]["reference_phones"],r["reference_phones"])
        with self.assertRaises(ValueError):accept(p,[dict(r,reference_phones=["t"])])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    for k in ("segments","dictionary","reviews","output"):p.add_argument("--"+k,type=pathlib.Path)
    p.add_argument("--dictionary-sha256")
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not all((a.segments,a.dictionary,a.output,a.dictionary_sha256)):p.error("local input paths and pinned dictionary hash required")
    try:
        data=a.dictionary.read_bytes();sha=hashlib.sha256(data).hexdigest();require(sha==a.dictionary_sha256,"dictionary hash mismatch")
        read=lambda f:[json.loads(s) for s in f.read_text().splitlines() if s.strip()]
        rows=propose(read(a.segments),read_dictionary(data.decode("utf8").splitlines()),sha)
        if a.reviews:rows=accept(rows,read(a.reviews))
        with a.output.open("x",encoding="utf8") as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    except Exception:raise SystemExit("Reference generation rejected; no private details logged.")
