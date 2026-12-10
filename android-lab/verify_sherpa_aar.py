"""Check only APK target ABIs and inspect packaged native dependencies."""
import argparse,pathlib,re,subprocess,tempfile,zipfile
ABIS=("arm64-v8a","x86_64")
ORT="libonnxruntime.so"
JNI="libsherpa-onnx-jni.so"
def unique(z):
    names=z.namelist()
    assert len(names)==len(set(names)),"duplicate ZIP entries"
    return set(names)
def needed(b):
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d)/"native.so";p.write_bytes(b)
        s=subprocess.check_output(["readelf","-d",str(p)],text=True)
        return re.findall(r"\(NEEDED\).*?\[(.*?)\]",s)
def main():
    p=argparse.ArgumentParser();p.add_argument("aar");p.add_argument("--apk");a=p.parse_args()
    with zipfile.ZipFile(a.aar) as z:
        names=unique(z)
        for abi in ABIS:
            j=f"jni/{abi}/{JNI}"
            assert j in names,f"missing Sherpa JNI for {abi}"
            assert f"jni/{abi}/{ORT}" not in names,f"duplicate ORT for target ABI {abi}"
            deps=needed(z.read(j))
            print("SHERPA_NATIVE",abi,"NEEDED",deps,flush=True)
            assert ORT not in deps,f"Sherpa JNI dynamically links ORT for {abi}"
            for n in sorted(names):
                if n.startswith(f"jni/{abi}/") and n.endswith(".so") and n!=j:
                    assert ORT not in needed(z.read(n)),f"unexpected shared ORT dependency {n}"
        print("SHERPA_NON_TARGET_ORT",sorted(n for n in names if n.endswith("/"+ORT)),flush=True)
        if a.apk:
            with zipfile.ZipFile(a.apk) as apk:
                actual=unique(apk)
                for abi in ABIS:
                    j=f"lib/{abi}/{JNI}"
                    assert j in actual,f"missing Sherpa JNI {abi}"
                    assert f"lib/{abi}/{ORT}" in actual and f"lib/{abi}/libonnxruntime4j_jni.so" in actual,f"missing Java ONNX runtime {abi}"
                    assert ORT not in needed(apk.read(j)),f"packaged Sherpa shared ORT dependency {abi}"
                    assert needed(apk.read(j))==needed(z.read(f"jni/{abi}/{JNI}")),f"packaged dependency contract changed {abi}"
                assert not any(n.startswith(("lib/x86/","lib/armeabi-v7a/")) for n in actual),"unexpected ABI in APK"
                print("APK_TARGET_NATIVE_CONTRACT_OK",ABIS,flush=True)
if __name__=="__main__":main()
