"""Public upstream metadata and source-only audit. Never execute downloaded code."""
import ast,json,urllib.request,urllib.error,urllib.parse,hashlib
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"WordQuest-research-source-audit","Accept":"application/json"}),timeout=45) as r:return json.load(r)
def emit(**v):print("UPSTREAM_AUDIT",json.dumps(v,allow_nan=False),flush=True)
for repo in ("Secondtonumb/IF-MDD","frank613/CTC-based-GOP"):
    try:
        meta=get("https://api.github.com/repos/"+repo);sha=get("https://api.github.com/repos/"+repo+"/commits/"+meta["default_branch"])["sha"]
        tree=get("https://api.github.com/repos/"+repo+"/git/trees/"+sha+"?recursive=1")
        paths=[x["path"] for x in tree["tree"] if x["type"]=="blob"]
        files=[x for x in paths if x.endswith((".py",".yaml",".yml",".sh"))]
        flags={};digest={}
        for path in files[:160]:
            with urllib.request.urlopen("https://raw.githubusercontent.com/"+repo+"/"+sha+"/"+urllib.parse.quote(path),timeout=45) as r:data=r.read(1_500_001)
            if len(data)>1_500_000:continue
            text=data.decode("utf-8",errors="replace");digest[path]=hashlib.sha256(data).hexdigest()
            risk=[t for t in ("torch.load","pickle.load","exec(","eval(","subprocess","os.system","trust_remote_code","!new:","!apply:","wget ","curl ") if t in text]
            if risk:flags[path]=risk
            if path.endswith(".py"):
                try:ast.parse(text)
                except SyntaxError:flags.setdefault(path,[]).append("syntax_check_failed")
        license=(meta.get("license") or {}).get("spdx_id");emit(repo=repo,revision=sha,license=license,license_files=[p for p in paths if p.upper().split("/")[-1].startswith(("LICENSE","COPYING"))],audited_files=len(digest),total_source_files=len(files),risk_flags=flags,complete=not tree.get("truncated") and len(digest)==len(files),execution_allowed=False)
    except Exception as e:emit(repo=repo,status="blocked",error_type=type(e).__name__,execution_allowed=False)
try:
    m=get("https://huggingface.co/api/models/Haopeng/CROTTC-IF-l2-arctic")
    emit(model="Haopeng/CROTTC-IF-l2-arctic",revision=m.get("sha"),license=(m.get("cardData") or {}).get("license"),gated=m.get("gated"),checkpoint_formats=[x["rfilename"] for x in m.get("siblings",[]) if x["rfilename"].endswith((".ckpt",".bin",".safetensors",".pt"))],execution_allowed=False)
except Exception as e:emit(model="CROTTC-IF",status="blocked",error_type=type(e).__name__,execution_allowed=False)
