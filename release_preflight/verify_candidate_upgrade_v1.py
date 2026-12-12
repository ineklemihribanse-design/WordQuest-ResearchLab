"""Read-only candidate APK upgrade gate, pinned to verified public baseline.
No installation/build/signing/upload. Structural gate does not establish
data migration, Android runtime usability or release approval.
"""
import argparse,hashlib,json,re,subprocess,unittest,zipfile
from pathlib import Path
from verify_apk_pronunciation_assets_v1 import audit

PACKAGE="com.kelimebulmacasi.a1.practice.fresh"
BASE_CODE=266
BASE_NAME="1.0.252"
BASE_CERT="29f9449cef86e511bb8256ca1db58580ff88dd1badd034ff79b81c6df662bce6"
BASE_SHA="de8872b66b1c03c037c8901dfbba17813b29b305740c0a4ac83c2bdeebfe775b"
def parse_badging(s):
    lines=[x for x in s.splitlines() if x.startswith("package: ")]
    if len(lines)!=1:raise ValueError("missing or ambiguous package")
    fields=dict(re.findall(r"([A-Za-z]+)='([^']*)'",lines[0]))
    if not {"name","versionCode","versionName"}<=fields.keys():raise ValueError("missing package fields")
    if not re.fullmatch("[0-9]+",fields["versionCode"]):raise ValueError("invalid version code")
    return fields["name"],int(fields["versionCode"]),fields["versionName"],any(x.strip()=="application-debuggable" for x in s.splitlines())
def parse_signer(s):
    # apksigner must already have returned success. Accept only the exact known signer.
    digests={m.lower() for m in re.findall(r"certificate SHA-256 digest:\s*([0-9a-fA-F]{64})\b",s)}
    if digests!={BASE_CERT}:raise ValueError("signer mismatch or multiple signer certificates")
    if not re.search(r"Verified using v[23] scheme .*?: true",s):raise ValueError("no verified v2/v3 signature")
    return BASE_CERT
def policy(badging,signer,expected_code,expected_name,baseline=False):
    package,code,name,debug=parse_badging(badging)
    if package!=PACKAGE:raise ValueError("wrong install/update package")
    if debug:raise ValueError("debuggable APK not suitable for release")
    if code!=expected_code or name!=expected_name:raise ValueError("version differs from authorized target")
    if baseline:
        if (code,name)!=(BASE_CODE,BASE_NAME):raise ValueError("wrong baseline")
    elif code<=BASE_CODE:raise ValueError("update must increase versionCode")
    cert=parse_signer(signer)
    return dict(package=package,version_code=code,version_name=name,signer_sha256=cert,debuggable=debug,version_policy_passed=True)
def run(args):
    result=subprocess.run(args,capture_output=True,text=True,check=True,timeout=180)
    return result.stdout
def verify(apk,aapt,apksigner,code,name,baseline=False):
    with apk.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    if baseline and sha!=BASE_SHA:raise ValueError("public baseline bytes differ")
    info=policy(run([aapt,"dump","badging",str(apk)]),run([apksigner,"verify","--verbose","--print-certs",str(apk)]),code,name,baseline)
    with zipfile.ZipFile(apk) as z:assets=audit(z,9023)
    return dict(apk_sha256=sha,apk_bytes=apk.stat().st_size,**info,pronunciation_assets=assets,baseline=baseline,structural_gate_passed=True,device_upgrade_verified=False,release_approved=False)
def fake_badging(code=267,name="1.0.253",package=PACKAGE,debug=False):
    return f"package: name='{package}' versionCode='{code}' versionName='{name}'\n"+("application-debuggable\n" if debug else "")
def fake_signer(cert=BASE_CERT):
    return "Verified using v2 scheme (APK Signature Scheme v2): true\nV3.0 Signer: certificate SHA-256 digest: "+cert+"\n"
class Tests(unittest.TestCase):
    def test_candidate(self):self.assertTrue(policy(fake_badging(),fake_signer(),267,"1.0.253")["version_policy_passed"])
    def test_baseline(self):self.assertTrue(policy(fake_badging(266,BASE_NAME),fake_signer(),266,BASE_NAME,True)["version_policy_passed"])
    def test_old(self):
        with self.assertRaises(ValueError):policy(fake_badging(266,BASE_NAME),fake_signer(),266,BASE_NAME)
    def test_wrong_signer(self):
        with self.assertRaises(ValueError):policy(fake_badging(),fake_signer("a"*64),267,"1.0.253")
    def test_multiple_signers(self):
        with self.assertRaises(ValueError):policy(fake_badging(),fake_signer()+fake_signer("a"*64),267,"1.0.253")
    def test_wrong_package(self):
        with self.assertRaises(ValueError):policy(fake_badging(package=PACKAGE+".test"),fake_signer(),267,"1.0.253")
    def test_debug(self):
        with self.assertRaises(ValueError):policy(fake_badging(debug=True),fake_signer(),267,"1.0.253")
    def test_wrong_version(self):
        with self.assertRaises(ValueError):policy(fake_badging(),fake_signer(),268,"1.0.254")
    def test_missing_scheme(self):
        with self.assertRaises(ValueError):policy(fake_badging(),fake_signer().replace(": true",": false"),267,"1.0.253")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--apk",type=Path);p.add_argument("--aapt");p.add_argument("--apksigner");p.add_argument("--expected-code",type=int);p.add_argument("--expected-name");p.add_argument("--baseline",action="store_true");a=p.parse_args()
    if a.selftest and not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.apk:
        if not all((a.aapt,a.apksigner,a.expected_code,a.expected_name)):p.error("explicit tools and authorized target version required")
        print(json.dumps(verify(a.apk,a.aapt,a.apksigner,a.expected_code,a.expected_name,a.baseline),indent=2,allow_nan=False))
    elif not a.selftest:p.error("--apk or --selftest required")
