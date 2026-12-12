"""Read-only pronunciation asset acceptance check for an existing APK.
Does not build, sign, install, or approve release. OGG magic != decode validity.
No IPA text or audio content exported. JSON report contains aggregate evidence.
"""
import argparse,collections,hashlib,io,json,re,zipfile,unittest
from pathlib import Path,PurePosixPath

ROOT="assets/pronunciation/"
MAX_META=8_000_000
MAX_CLIP=5_000_000
SAMPLE_WORDS=("water","schedule","ship","sheep","three","tree","bad","bed")
def read(z,name,cap):
    i=z.getinfo(name)
    if not 0<i.file_size<=cap:raise ValueError("unexpected asset size: "+name)
    with z.open(i) as f:b=f.read(cap+1)
    if len(b)!=i.file_size:raise ValueError("asset length: "+name)
    return b
def audit(z,expected_count=None):
    entries=z.namelist();counts=collections.Counter(entries)
    if any(n>1 for k,n in counts.items() if k.startswith(ROOT)):raise ValueError("duplicate pronunciation asset")
    if any(PurePosixPath(k).is_absolute() or ".." in PurePosixPath(k).parts for k in entries):raise ValueError("unsafe archive path")
    md=json.loads(read(z,ROOT+"manifest.json",MAX_META));ip=json.loads(read(z,ROOT+"ipa.json",MAX_META))
    w=md["words"];e=ip["entries"];assert isinstance(w,dict) and isinstance(e,dict)
    if expected_count is not None and len(w)!=expected_count:raise ValueError("word count differs from pinned candidate")
    if not w or set(w)!=set(e):raise ValueError("IPA/audio key mismatch")
    if md.get("clipsPerRegion")!=len(w):raise ValueError("declared clip count mismatch")
    if set(md.get("speechProfiles",{}))!={"en-us","en-gb"}:raise ValueError("regional profiles missing")
    if md["speechProfiles"]["en-us"]==md["speechProfiles"]["en-gb"]:raise ValueError("same region profile")
    if len(set(w.values()))!=len(w):raise ValueError("duplicate asset identifier")
    required=set();same=0;sampled={}
    for word,identifier in w.items():
        if not isinstance(identifier,str) or not re.fullmatch("[0-9a-f]{16}",identifier):raise ValueError("invalid clip identifier")
        if word!=re.sub(r"\s+"," ",word.strip().lower()):raise ValueError("non-normalized dictionary key")
        if any(not isinstance(e[word].get(k),str) or not e[word][k].strip() for k in ("us","uk")):raise ValueError("missing IPA region")
        names=[ROOT+r+"/"+identifier+".ogg" for r in ("en-us","en-gb")]
        required.update(names)
        hashes=[]
        for name in names:
            if name not in counts:raise ValueError("missing clip: "+name)
            b=read(z,name,MAX_CLIP)
            if len(b)<27 or b[:4]!=b"OggS" or b[4]!=0:raise ValueError("invalid OGG header: "+name)
            hashes.append(hashlib.sha256(b).hexdigest())
            # Android AssetManager.openFd requires uncompressed assets.
            if z.getinfo(name).compress_type!=zipfile.ZIP_STORED:raise ValueError("compressed OGG cannot be opened via openFd: "+name)
        same+=hashes[0]==hashes[1]
        if word in SAMPLE_WORDS:sampled[word]={"distinct_bytes":hashes[0]!=hashes[1],"regions":2}
    present={n for n in entries if n.startswith((ROOT+"en-us/",ROOT+"en-gb/")) and n.endswith(".ogg")}
    extra=present-required
    if extra:raise ValueError("unreferenced regional clips")
    return dict(words=len(w),ipa_entries=len(e),regional_clips=len(required),same_bytes_across_regions=same,distinct_ipa=sum(e[k]["us"]!=e[k]["uk"] for k in w),sampled=sampled,archive_header_and_storage_gate_passed=True,scope="archive asset structure, OGG header and storage only; no OGG decoding, speech accuracy, APK signature, device installation or playback verified",release_approved=False)

def fake(mode=None):
    b=io.BytesIO();identifier="0123456789abcdef";word="water"
    with zipfile.ZipFile(b,"w") as z:
        z.writestr(ROOT+"manifest.json",json.dumps(dict(words={word:identifier},clipsPerRegion=1,speechProfiles={"en-us":"espeak-us","en-gb":"espeak-gb"})))
        z.writestr(ROOT+"ipa.json",json.dumps(dict(entries={word:{"us":"w","uk":"v"}} if mode!="mismatch" else {})))
        for r in ("en-us","en-gb"):
            if mode=="missing" and r=="en-gb":continue
            name=ROOT+r+"/"+identifier+".ogg"
            data=(b"bad!" if mode=="bad" else b"OggS")+b"\x00"*23+r.encode()
            z.writestr(name,data,compress_type=zipfile.ZIP_DEFLATED if mode=="compressed" else zipfile.ZIP_STORED)
        if mode=="extra":z.writestr(ROOT+"en-us/aaaaaaaaaaaaaaaa.ogg",b"OggS"+b"\x00"*27)
    b.seek(0);return b
class Tests(unittest.TestCase):
    def test_ok(self):
        with zipfile.ZipFile(fake()) as z:self.assertEqual(audit(z,1)["regional_clips"],2)
    def test_invalid(self):
        for mode in ("missing","mismatch","bad","compressed","extra"):
            with self.subTest(mode=mode),zipfile.ZipFile(fake(mode)) as z,self.assertRaises(ValueError):audit(z,1)
    def test_count(self):
        with zipfile.ZipFile(fake()) as z,self.assertRaises(ValueError):audit(z,9023)
    def test_no_release(self):
        with zipfile.ZipFile(fake()) as z:self.assertFalse(audit(z)["release_approved"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--apk",type=Path);p.add_argument("--expected-count",type=int,default=9023);p.add_argument("--selftest",action="store_true");a=p.parse_args()
    if a.selftest:
        if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.apk:
        with a.apk.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
        with zipfile.ZipFile(a.apk) as z:r=audit(z,a.expected_count)
        print(json.dumps(dict(apk_sha256=h,apk_bytes=a.apk.stat().st_size,**r),allow_nan=False,indent=2))
    elif not a.selftest:p.error("--apk or --selftest required")
