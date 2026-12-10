"""Metadata-only access/rights review and local lexical policy regression.
No gated downloads, no external code execution, no raw data redistribution.
"""
import json,urllib.request,re,hashlib
from huggingface_hub import HfApi
def emit(tag,**kw):print(tag,json.dumps(kw,allow_nan=False),flush=True)
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"SpeechLab-research-metadata"}),timeout=35) as r:return json.load(r)
def model_data():
    api=HfApi(token=False)
    for kind,repo in [("model","KoelLabs/xlsr-english-01"),("model","facebook/wav2vec2-xlsr-53-espeak-cv-ft"),("dataset","KoelLabs/EpaDB"),("dataset","KoelLabs/SpeechOcean"),("dataset","KoelLabs/L2Arctic")]:
        try:
            m=(api.model_info if kind=="model" else api.dataset_info)(repo,files_metadata=True)
            card=m.card_data.to_dict() if m.card_data else {};emit("SOURCE_METADATA",kind=kind,repo=repo,revision=m.sha,gated=m.gated,private=m.private,license=card.get("license"),dataset_sources=card.get("datasets"),status="access_required" if m.gated or m.private else "metadata_reviewed",payload_downloaded=False)
        except Exception as e:emit("SOURCE_METADATA",kind=kind,repo=repo,status="unverified",error_type=type(e).__name__)
    for name,num in [("MRP",20628795),("MRPL2",22690685),("MRPL2_original",20365864)]:
        try:
            r=get("https://zenodo.org/api/records/"+str(num));m=r.get("metadata",{})
            emit("SOURCE_METADATA",name=name,record=num,access=m.get("access_right") or r.get("access",{}).get("status"),license=m.get("license"),files=[dict(size=f.get("size")) for f in r.get("files",[])],payload_downloaded=False)
        except Exception as e:emit("SOURCE_METADATA",name=name,record=num,status="unverified",error_type=type(e).__name__)
    # The PEDBench project page promises an eventual release, not a current
    # public download. Search official HF metadata without assuming access.
    try:
        hits=list(api.list_datasets(search="PEDBench",limit=20));emit("PEDBENCH_DISCOVERY",matches=[dict(repo=h.id,gated=getattr(h,"gated",None)) for h in hits],status="manual_author_identity_and_license_review",payload_downloaded=False)
    except Exception as e:emit("PEDBENCH_DISCOVERY",status="unverified",error_type=type(e).__name__)
    emit("CORPTES_STATUS",source="https://tezara.org/theses/1005976",status="author_access_and_annotation_terms_required",payload_downloaded=False)
def lexicon():
    # Research only: repo overall MIT, US dictionary MIT, UK source GPL-3.
    # Keep only aggregate metrics; no dictionary copies or product integration.
    repo="open-dict-data/ipa-dict";head="972cd67dd5f96bc5660e28070cde26e3928abcd7"
    assert re.fullmatch(r"[0-9a-f]{40}",head)
    def read(locale):
        u="https://raw.githubusercontent.com/"+repo+"/"+head+"/data/"+locale+".txt"
        with urllib.request.urlopen(u,timeout=60) as r:b=r.read(20_000_001)
        assert 0<len(b)<=20_000_000
        out={}
        for row in b.decode("utf-8").splitlines():
            if "\t" not in row:continue
            w,v=row.split("\t",1);w=w.lower()
            if not re.fullmatch("[a-z]+",w):continue
            vals={re.sub(r"[/ˈˌ.\s]","",x.strip()) for x in v.split(",")}
            vals.discard("")
            if vals:out.setdefault(w,set()).update(vals)
        emit("LEXICON_SOURCE",locale=locale,revision=head,sha256=hashlib.sha256(b).hexdigest(),entries=len(out),license="MIT" if locale=="en_US" else "GPL-3.0",research_only=True)
        return out
    us,uk=read("en_US"),read("en_UK")
    shared=sorted(us.keys()&uk.keys());assert len(shared)>1000
    # Three lexical policies: US only, UK only, union. These are dictionary
    # acceptance tests, not audio/phoneme accuracy or verified allophones.
    for name in ("US_only","UK_only","US_UK_union"):
        accepted=total=0;foreign=0
        for w in shared:
            allowed=us[w] if name=="US_only" else uk[w] if name=="UK_only" else us[w]|uk[w]
            for v in us[w]|uk[w]:
                total+=1;accepted+=v in allowed
        for a,b in [("ship","sheep"),("three","tree"),("bad","bed"),("full","fool"),("light","right")]:
            if a not in us or b not in us or a not in uk or b not in uk:continue
            av=us[a] if name=="US_only" else uk[a] if name=="UK_only" else us[a]|uk[a]
            bv=us[b]|uk[b];foreign+=len(av&bv)
        emit("LEXICON_POLICY",policy=name,shared_words=len(shared),accepted=accepted,total=total,reference_variant_coverage=accepted/max(1,total),minimal_pair_collisions=foreign,scope="dictionary-only regression; no acoustic validation",release_approved=False)
if __name__=="__main__":
    model_data()
    try:lexicon()
    except Exception as e:
        emit("LEXICON_BLOCKED",error_type=type(e).__name__,http_status=getattr(e,"code",None));raise
    emit("SOURCE_TERMINAL",release_approved=False)
