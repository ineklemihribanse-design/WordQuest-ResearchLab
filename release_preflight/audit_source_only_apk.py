"""Isolated source-only research APK audit. No production signing or model assets.
The build has a distinct ID so it cannot replace existing WordQuest/Lab installs."""
import hashlib,json,re,subprocess,sys,tempfile,zipfile
from pathlib import Path
from check_android import inspect_apk
def run(apk,bt):
    def cmd(*args):return subprocess.check_output([str(x) for x in args],text=True,stderr=subprocess.STDOUT)
    badging=cmd(bt/"aapt","dump","badging",apk)
    assert "package: name='com.wordquest.speechlab.research.preflight'" in badging
    assert "versionCode='1'" in badging and "versionName='0.1-research'" in badging
    sig=cmd(bt/"apksigner","verify","--print-certs",apk)
    cert=re.findall(r"certificate SHA-256 digest: ([a-fA-F0-9]+)",sig);assert len(cert)==1 and len(cert[0])==64
    basic=inspect_apk(apk)
    with zipfile.ZipFile(apk) as z, tempfile.TemporaryDirectory() as w:
        # No generated weights/voice/dataset/audio assets in this build.
        assets=[n for n in z.namelist() if n.startswith("assets/") and not n.endswith("/")]
        assert not assets,assets[:10]
        elf={}
        for n in z.namelist():
            if not n.startswith("lib/") or not n.endswith(".so"):continue
            p=Path(w)/"native.so";p.write_bytes(z.read(n))
            program=cmd("readelf","-W","-l",p)
            align=[int(line.split()[-1],16) for line in program.splitlines() if line.strip().startswith("LOAD ")]
            assert align and all(x>0 for x in align)
            elf[n]=dict(min_load_alignment=min(align),page16k_compatible=all(x>=16384 for x in align))
        assert elf
    zipcheck=subprocess.run([str(bt/"zipalign"),"-c","-P","16","4",str(apk)],capture_output=True,text=True)
    out=dict(package="com.wordquest.speechlab.research.preflight",version_code=1,version_name="0.1-research",source_only=True,apk_sha256=basic["sha256"],apk_bytes=basic["bytes"],signer_sha256=cert[0],signature_verified=True,debug_signer_ephemeral=True,assets=assets,native=elf,zip_16k_aligned=zipcheck.returncode==0,elf_16k_aligned=all(x["page16k_compatible"] for x in elf.values()),physical_device_verified=False,release_eligible=False,apk_built=True,scope="isolated source-only debug test APK; no model files, no production upgrade; native alignment report is not device acceptance")
    print("SOURCE_ONLY_APK",json.dumps(out,allow_nan=False),flush=True)
if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
