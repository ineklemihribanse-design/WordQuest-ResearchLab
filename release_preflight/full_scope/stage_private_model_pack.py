"""Run one actual pinned model preparation recipe and stage a private research pack.
No APK integration, no signing, no distribution. Use a dedicated research checkout
and provision dependencies in an isolated environment before running.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()

def inventory(root):
    entries={}
    total=0
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError("symlink rejected")
        if p.is_file():
            size=p.stat().st_size
            total+=size
            if total>650*1024**2 or len(entries)>=15000:
                raise ValueError("pack exceeds bounded inventory")
            name=p.relative_to(root).as_posix()
            entries[name]={"bytes":size,"sha256":sha(p)}
    if not entries or not total:
        raise ValueError("empty pack")
    return entries

def check_manifest(root,files,asset):
    name="model.json" if asset=="stress-mobile" else "manifest.json"
    d=json.loads((root/name).read_text())
    if d.get("release_approved") is not False:
        raise ValueError("unexpected research approval")
    if "NOTICE.txt" not in files or files["NOTICE.txt"]["bytes"]<=0:
        raise ValueError("missing notice")
    expected=d.get("files")
    if expected is None and "model.onnx" in files:
        expected={"model.onnx":{"bytes":d.get("bytes"),"sha256":d.get("sha256")}}
    if expected is not None:
        for n,v in expected.items():
            if n not in files or files[n]["bytes"]!=v.get("bytes") or files[n]["sha256"]!=v.get("sha256"):
                raise ValueError("manifest mismatch: "+n)
    if asset=="language-mobile":
        if files.get("weights.f32",{}).get("bytes")!=66*8193*4:
            raise ValueError("unexpected language weight size")
    if asset=="stress-mobile":
        if "weights" not in d or "bias" not in d:
            raise ValueError("missing stress weights")
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout",type=Path,required=True)
    p.add_argument("--asset",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--execute",action="store_true",help="explicitly permit downloads/training in the dedicated local checkout")
    a=p.parse_args()
    registry=json.loads(Path(__file__).with_name("pack_recipe_registry.json").read_text())
    if a.asset not in registry["assets"]:
        p.error("unknown asset")
    if not a.execute:
        p.error("pass --execute to run the selected recipe")
    root=a.checkout.resolve(strict=True); out=a.output.resolve()
    if out==root or root in out.parents:
        p.error("output must be outside the research checkout")
    if git(root,"rev-parse","HEAD")!=registry["source_commit"]:
        p.error("checkout the exact registry commit in a dedicated clone")
    if git(root,"status","--porcelain"):
        p.error("dedicated checkout must be clean")
    spec=registry["assets"][a.asset]; recipe=root/spec["recipe"]; src=root/spec["output"]
    if git(root,"hash-object",str(recipe))!=spec["blob"]:
        raise ValueError("recipe content mismatch")
    if src.exists() and any(src.iterdir()):
        p.error("asset directory already populated; use a fresh dedicated checkout, never delete original models")
    if out.exists():
        p.error("output already exists")
    subprocess.run([sys.executable,"-u",str(recipe)],cwd=root,check=True)
    files=inventory(src); d=check_manifest(src,files,a.asset)
    out.mkdir(parents=True,exist_ok=False)
    try:
        shutil.copytree(src,out/"files")
        if inventory(out/"files")!=files:
            raise ValueError("staged bytes mismatch")
        report={"asset":a.asset,"source_commit":registry["source_commit"],"recipe_blob":spec["blob"],
                "files":files,"total_bytes":sum(v["bytes"] for v in files.values()),
                "source_manifest":d,"research_bytes_staged":True,
                "android_runtime_verified":False,"redistribution_approved":False,"release_approved":False}
        (out/"inventory.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(json.dumps({"asset":a.asset,"files":len(files),"total_bytes":report["total_bytes"],"release_approved":False}))
    except Exception:
        (out/"INCOMPLETE.txt").write_text("Do not use as an accepted model pack.\n")
        raise

if __name__=="__main__":
    main()
