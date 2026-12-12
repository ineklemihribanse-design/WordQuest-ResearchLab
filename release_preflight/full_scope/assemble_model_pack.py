"""Assemble file-only ZIP and detached manifest for VerifiedModelPack.
Private QA preparation only. Signing is a separate owner-controlled step.
"""
import argparse, hashlib, json, re, stat, zipfile
from pathlib import Path
MAX_BYTES=650*1024**2
MAX_FILES=15000

def valid(name):
    return bool(name) and len(name.encode('utf-16-le'))//2<=512 and all(
        x not in ('','.','..') and all(32<=ord(c)!=127 and c not in '\\:%?#' for c in x)
        for x in name.split('/'))

def assemble(stage, output, asset, revision):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}',asset) or not re.fullmatch(r'[a-f0-9]{40,64}',revision):
        raise ValueError('invalid identity')
    stage=Path(stage).resolve(strict=True); output=Path(output).resolve()
    if output==stage or stage in output.parents:
        raise ValueError('output must be separate')
    report=json.loads((stage/'inventory.json').read_text(encoding='utf-8'))
    if report.get('asset')!=asset or report.get('research_bytes_staged') is not True:
        raise ValueError('wrong stage identity')
    root=stage/'files'; expected=report['files']; actual={}; total=0
    if not root.is_dir() or root.is_symlink(): raise ValueError('invalid payload')
    for p in sorted(root.rglob('*')):
        if p.is_symlink(): raise ValueError('symlink')
        if p.is_dir(): continue
        if not p.is_file(): raise ValueError('nonregular file')
        n=p.relative_to(root).as_posix()
        if not valid(n): raise ValueError('invalid path')
        total+=p.stat().st_size
        if total>MAX_BYTES or len(actual)>=MAX_FILES: raise ValueError('limit')
        with p.open('rb') as f: actual[n]={'bytes':p.stat().st_size,'sha256':hashlib.file_digest(f,'sha256').hexdigest()}
    if actual!=expected or total<=0 or actual.get('NOTICE.txt',{}).get('bytes',0)<=0:
        raise ValueError('inventory mismatch or missing notice')
    manifest=('WQ-MODEL-PACK-1\nasset\t'+asset+'\nrevision\t'+revision+'\n'+''.join(
        f"{n}\t{v['bytes']}\t{v['sha256']}\n" for n,v in sorted(actual.items()))).encode('utf-8')
    if len(manifest)>8*1024**2: raise ValueError('manifest limit')
    output.mkdir(parents=True,exist_ok=False)
    try:
        with zipfile.ZipFile(output/'payload.zip','w',compression=zipfile.ZIP_STORED) as z:
            for n in sorted(actual): z.write(root/n,n)
        with zipfile.ZipFile(output/'payload.zip') as z:
            if len(z.infolist())!=len(actual) or set(z.namelist())!=set(actual): raise ValueError('ZIP inventory')
            for i in z.infolist():
                if i.is_dir() or stat.S_ISLNK(i.external_attr>>16) or i.file_size!=actual[i.filename]['bytes']: raise ValueError('ZIP entry')
                with z.open(i) as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=actual[i.filename]['sha256']: raise ValueError('ZIP content mismatch')
        (output/'manifest.tsv').write_bytes(manifest)
        result={'asset':asset,'revision':revision,'files':len(actual),'bytes':total,'manifest_sha256':hashlib.sha256(manifest).hexdigest(),'signed':False,'release_approved':False}
        (output/'UNSIGNED-QA.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        return result
    except Exception:
        (output/'INCOMPLETE.txt').write_text('Do not use this payload.\n')
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--asset',required=True); p.add_argument('--revision',required=True)
    a=p.parse_args(); print(json.dumps(assemble(a.stage,a.output,a.asset,a.revision)))
if __name__=='__main__': main()
