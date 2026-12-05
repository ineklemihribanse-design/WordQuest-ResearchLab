"""WordQuest SpeechData Engine v0.1: offline permission-first source intake.
No scraping, downloading, audio, speaker identification or license inference.
The private registry records evidence reviewed by a human custodian.
Only synthetic fixtures are permitted in public CI.
"""
import argparse, hashlib, json, pathlib, re, unittest
from urllib.parse import urlparse
from collections import Counter

SCHEMA="wq-speech-source-v1"
ID=re.compile(r"^[A-Za-z0-9_-]{1,128}$")
SHA=re.compile(r"^[0-9a-f]{64}$")
def require(ok,message):
    if not ok:raise ValueError(message)
def valid_id(x):return isinstance(x,str) and ID.fullmatch(x) is not None
def validate(rows):
    by_id={}; by_asset=set(); counts=Counter()
    for r in rows:
        require(isinstance(r,dict) and r.get("schema")==SCHEMA,"invalid source schema")
        sid=r.get("source_id");require(valid_id(sid) and sid not in by_id,"duplicate or invalid source ID")
        kind=r.get("kind");require(kind in ("youtube","direct_contribution","licensed_corpus"),"unknown source type")
        require(r.get("status") in ("candidate","blocked","approved"),"invalid source status")
        if kind=="youtube":
            url=urlparse(r.get("source_url",""))
            require(url.scheme=="https" and url.hostname in ("www.youtube.com","youtube.com","youtu.be") and not url.username and not url.password,"invalid YouTube URL")
        counts[r["status"]]+=1
        by_id[sid]=r
        if r["status"]!="approved":continue
        # Approval records are assertions, not automated legal verification.
        for k in ("rights_evidence_id","speaker_permission_id","reviewer_id","acquisition_permission_id"):
            require(valid_id(r.get(k)),"missing documented permission evidence")
        for k in ("adult_confirmed","self_reported_l1_confirmed","research_permission","acquisition_permission","rights_reviewed"):
            require(r.get(k) is True,"required permission or provenance missing")
        scope=r.get("use_scope","commercial_allowed")
        require(scope in ("personal_research_only","commercial_allowed"),"invalid use scope")
        require(type(r.get("commercial_training_permission")) is bool,"commercial permission must be explicit")
        require(scope=="personal_research_only" or r["commercial_training_permission"] is True,"commercial permission missing")
        counts["personal_research_only" if scope=="personal_research_only" else "commercial_allowed"]+=1
        require(isinstance(r.get("self_reported_l1"),str) and r["self_reported_l1"].strip(),"missing L1")
        require(valid_id(r.get("speaker_id")),"missing private speaker ID")
        require(r.get("acquisition_method") in ("creator_original","authorized_export","licensed_corpus_download"),"unapproved acquisition route")
        if kind=="youtube":
            require(r["acquisition_method"] in ("creator_original","authorized_export"),"YouTube source requires separately authorized acquisition")
        digest=r.get("asset_sha256")
        require(isinstance(digest,str) and SHA.fullmatch(digest) and digest not in by_asset,"missing or duplicate source hash")
        by_asset.add(digest)
        counts["approved_turkish"]+=int(r["self_reported_l1"].strip().casefold() in ("turkish","türkçe","turkce"))
    return by_id,dict(counts)

def report(rows):
    _,counts=validate(rows)
    return {"schema":SCHEMA,"aggregate_only":True,"release_approved":False,"source_counts":counts,
            "limitation":"Registry assertions require independent documentary review. Approval does not certify label quality or authorize additional platform downloads."}
class Tests(unittest.TestCase):
    def approved(self):
        return dict(schema=SCHEMA,source_id="fixture",kind="youtube",status="approved",source_url="https://www.youtube.com/watch?v=fixture",
          rights_evidence_id="rights",speaker_permission_id="consent",reviewer_id="reviewer",acquisition_permission_id="permission",
          adult_confirmed=True,self_reported_l1_confirmed=True,research_permission=True,commercial_training_permission=True,acquisition_permission=True,rights_reviewed=True,
          self_reported_l1="Turkish",speaker_id="fixture_speaker",acquisition_method="creator_original",asset_sha256="a"*64)
    def test_candidate(self):
        r=dict(schema=SCHEMA,source_id="candidate",kind="youtube",status="candidate",source_url="https://youtu.be/fixture")
        self.assertEqual(report([r])["source_counts"],{"candidate":1})
    def test_approved(self):
        self.assertEqual(report([self.approved()])["source_counts"]["approved_turkish"],1)
    def test_missing_permissions(self):
        for field in ("speaker_permission_id","acquisition_permission","commercial_training_permission","adult_confirmed","rights_reviewed"):
            r=self.approved();r.pop(field)
            with self.assertRaises(ValueError):validate([r])
    def test_personal_research_only(self):
        r=dict(self.approved(),use_scope="personal_research_only",commercial_training_permission=False)
        self.assertEqual(report([r])["source_counts"]["personal_research_only"],1)
        with self.assertRaises(ValueError):validate([dict(r,research_permission=False)])
        with self.assertRaises(ValueError):validate([dict(r,use_scope="commercial_allowed")])
    def test_wrong_acquisition(self):
        r=self.approved();r["acquisition_method"]="scrape"
        with self.assertRaises(ValueError):validate([r])
    def test_duplicate(self):
        r=self.approved()
        with self.assertRaises(ValueError):validate([r,dict(r,source_id="second")])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--registry",type=pathlib.Path);p.add_argument("--report",type=pathlib.Path)
    a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(not r.wasSuccessful())
    if not a.registry or not a.report:p.error("private registry and report required")
    try:
        rows=[json.loads(s) for s in a.registry.read_text().splitlines() if s.strip()]
        a.report.write_text(json.dumps(report(rows),indent=2))
    except Exception:raise SystemExit("Source registry rejected; no private data logged.")
