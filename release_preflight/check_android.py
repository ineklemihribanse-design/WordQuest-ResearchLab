"""Read-only Android package preflight. Never builds/signs/publishes.
APK ZIP inspection does not verify Android identity, signing or ELF page alignment.
"""
import argparse,hashlib,json,re,stat,tempfile,unittest,zipfile
from pathlib import Path,PurePosixPath
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
NS="{http://schemas.android.com/apk/res/android}"
PROD="com.kelimebulmacasi.a1.practice.fresh"
LAB="com.wordquest.speechlab.research"
CENTER="com.wordquestai.releasecenter"
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def check_config(gradle,manifest):
    def val(k):
        a=re.findall(r"^\s*"+k+r"\s+['\"]?([\w.\-]+)",gradle,re.M)
        if len(a)!=1:raise ValueError("ambiguous "+k)
        return a[0]
    app=val("applicationId");code=int(val("versionCode"));version=val("versionName")
    tree=ET.fromstring(manifest);apps=tree.findall("application")
    if len(apps)!=1:raise ValueError("application count")
    perms={p.get(NS+"name") for p in tree.findall("uses-permission")}
    abi=re.findall(r"['\"]([^'\"]+)['\"]",next((l for l in gradle.splitlines() if "abiFilters" in l),""))
    r=dict(package=app,version_code=code,version_name=version,compile_sdk=int(val("compileSdk")),min_sdk=int(val("minSdk")),target_sdk=int(val("targetSdk")),abis=sorted(abi),permissions=sorted(perms))
    if app!=LAB or app in (PROD,CENTER):raise ValueError("package separation")
    if code<1 or "research" not in version:raise ValueError("research version boundary")
    if set(abi)!={"arm64-v8a","x86_64"}:raise ValueError("unexpected ABI")
    if perms!={"android.permission.RECORD_AUDIO"}:raise ValueError("permission review required")
    if apps[0].get(NS+"allowBackup")!="false":raise ValueError("backup boundary")
    return r
def inspect_apk(path):
    if not path.is_file() or not 0<path.stat().st_size<=2*1024**3:raise ValueError("APK size")
    with zipfile.ZipFile(path) as z:
        entries=z.infolist()
        if len(entries)>50000 or sum(i.file_size for i in entries)>4*1024**3:raise ValueError("archive limits")
        names=set();libs={}
        for i in entries:
            p=PurePosixPath(i.filename)
            if i.filename in names or p.is_absolute() or ".." in p.parts or "\\" in i.filename or i.flag_bits&1 or stat.S_ISLNK(i.external_attr>>16):raise ValueError("unsafe archive entry")
            names.add(i.filename)
            if len(p.parts)==3 and p.parts[0]=="lib" and p.suffix==".so":
                libs.setdefault(p.parts[1],[]).append(p.name)
                with z.open(i) as f:
                    head=f.read(20)
                machine={"arm64-v8a":183,"x86_64":62}.get(p.parts[1])
                if machine is None or len(head)<20 or head[:6]!=b"\x7fELF\x02\x01" or int.from_bytes(head[18:20],"little")!=machine:raise ValueError("native ABI header mismatch")
        if not {"AndroidManifest.xml","classes.dex"}<=names or set(libs)!={"arm64-v8a","x86_64"}:raise ValueError("missing APK structure")
        if set(libs["arm64-v8a"])!=set(libs["x86_64"]):raise ValueError("asymmetric native inventory requires review")
    return dict(bytes=path.stat().st_size,sha256=digest(path),native_libraries={k:sorted(v) for k,v in libs.items()},zip_structure_checked=True,signer_verified=False,package_identity_verified=False,page_alignment_verified=False,full_crc_verified=False)
def report(root=ROOT,apk=None):
    g=root/"android-lab/app/build.gradle";m=root/"android-lab/app/src/main/AndroidManifest.xml"
    return dict(source_static_check=True,config=check_config(g.read_text(),m.read_text()),source_sha256={str(p.relative_to(root)):digest(p) for p in (g,m)},apk=inspect_apk(apk) if apk else None,blockers=["owner_approved_fresh_build","actual_apk_package_and_signer","16k_native_alignment_and_dependencies","production_archive_head_and_upgrade","rights_cleared_model_lineage","independent_pronunciation_and_teacher_acceptance","actual_arm64_runtime","physical_audio_routes_latency_and_device_budgets","signed_user_data_upgrade"],release_eligible=False,apk_built=False)
class Tests(unittest.TestCase):
    def setUp(self):
        self.g=(ROOT/"android-lab/app/build.gradle").read_text();self.m=(ROOT/"android-lab/app/src/main/AndroidManifest.xml").read_text()
    def test_source(self):self.assertEqual(check_config(self.g,self.m)["package"],LAB)
    def test_production_collision(self):
        with self.assertRaises(ValueError):check_config(self.g.replace(LAB,PROD),self.m)
    def test_center_collision(self):
        with self.assertRaises(ValueError):check_config(self.g.replace(LAB,CENTER),self.m)
    def test_extra_perm(self):
        with self.assertRaises(ValueError):check_config(self.g,self.m.replace("<application",'<uses-permission android:name="android.permission.INTERNET"/><application'))
    def test_backup(self):
        with self.assertRaises(ValueError):check_config(self.g,self.m.replace('allowBackup="false"','allowBackup="true"'))
    def test_abi(self):
        with self.assertRaises(ValueError):check_config(self.g.replace("'x86_64'","'x86'"),self.m)
    def test_version(self):
        with self.assertRaises(ValueError):check_config(self.g.replace("0.1-research","1.0"),self.m)
    def fixture(self,p,wrong=False,unsafe=False):
        with zipfile.ZipFile(p,"w") as z:
            z.writestr("AndroidManifest.xml",b"fixture");z.writestr("classes.dex",b"fixture")
            for abi,m in (("arm64-v8a",183),("x86_64",62)):
                z.writestr("lib/"+abi+"/libexample.so",b"\x7fELF\x02\x01"+b"\0"*12+(0 if wrong else m).to_bytes(2,"little"))
            if unsafe:z.writestr("../escape",b"x")
    def test_archive_never_approved(self):
        with tempfile.TemporaryDirectory() as w:
            p=Path(w)/"fixture.apk";self.fixture(p);d=report(apk=p);self.assertFalse(d["release_eligible"]);self.assertFalse(d["apk"]["signer_verified"])
    def test_unsafe_entry(self):
        with tempfile.TemporaryDirectory() as w:
            p=Path(w)/"fixture.apk";self.fixture(p,unsafe=True)
            with self.assertRaises(ValueError):inspect_apk(p)
    def test_wrong_elf(self):
        with tempfile.TemporaryDirectory() as w:
            p=Path(w)/"fixture.apk";self.fixture(p,wrong=True)
            with self.assertRaises(ValueError):inspect_apk(p)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--apk",type=Path);a=p.parse_args()
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));assert r.wasSuccessful()
    print("ANDROID_PREFLIGHT",json.dumps(report(apk=a.apk),allow_nan=False),flush=True)
