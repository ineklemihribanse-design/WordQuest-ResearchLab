"""Recover historical models from owner-local private APK, never install it.
Requires original private draft APK + checksum file and Android apksigner.
Output private research staging only, not signed production model packs.
"""
import argparse, hashlib, json, re, stat, subprocess, zipfile
from pathlib import Path
from assemble_model_pack import valid
APK_SIZE=592771319
CERT='3ffb1d6e1831282fd215c7de1a674444f43c2eddbe99af337234aa6d405003e9'
LENA_PREFIX='assets/offline/lena/'
MODEL_HASH='b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11'
Q4_HASH='f151e16df4b8fa10650c03eb8908a3a0dddc8936171be23adce72f5ef059fb0e'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check_apk(apk,checksum,apksigner):
    # Original GitHub draft checksum must be obtained from the trusted owner account.
    if checksum.stat().st_size>1024: raise ValueError('checksum file size')
    m=re.fullmatch(r'([0-9a-f]{64})\s+\*?(?:dist/)?SpeechLab-Lena-1\.7-ALL-VOICES-TEST\.apk\s*',checksum.read_text())
    if not m or apk.stat().st_size!=APK_SIZE or sha(apk)!=m[1]:raise ValueError('historical APK identity mismatch')
    p=subprocess.run([str(apksigner),'verify','--verbose','--print-certs',str(apk)],capture_output=True,text=True,check=True)
    certs=re.findall(r'^Signer #\d+ certificate SHA-256 digest:\s*([0-9a-fA-F]{64})\s*$',p.stdout,re.M)
    if len(certs)!=1 or certs[0].lower()!=CERT:raise ValueError('unexpected historical signer')
    return m[1]

def parse_manifest(raw):
    if len(raw)>1024*1024:raise ValueError('manifest too large')
    entries={}
    for line in raw.decode('utf-8').splitlines():
        n,s,h=line.split('\t')
        if not valid(n) or n in entries or not s.isdecimal() or not re.fullmatch('[0-9a-f]{64}',h):raise ValueError('invalid file record')
        entries[n]={'bytes':int(s),'sha256':h}
    if len(entries)!=361 or sum(x['bytes'] for x in entries.values())!=384088732:raise ValueError('historical manifest mismatch')
    if entries.get('model.onnx')!={'bytes':325560556,'sha256':MODEL_HASH}:raise ValueError('wrong Kokoro model')
    for n in ['voices.bin','tokens.txt','lexicon-us-en.txt','lexicon-gb-en.txt','LICENSE']:
        if n not in entries:raise ValueError('missing '+n)
    if not any(n.startswith('espeak-ng-data/') for n in entries):raise ValueError('missing phoneme data')
    return entries

def extract(z,entry,dest,meta):
    i=z.getinfo(entry)
    if i.is_dir() or stat.S_ISLNK(i.external_attr>>16) or i.flag_bits&1 or i.file_size!=meta['bytes']:raise ValueError('invalid ZIP entry '+entry)
    dest.parent.mkdir(parents=True,exist_ok=True); h=hashlib.sha256(); count=0
    with z.open(i) as f,dest.open('xb') as o:
        while b:=f.read(1024*1024):
            count+=len(b)
            if count>meta['bytes']:raise ValueError('oversized entry')
            h.update(b);o.write(b)
    if count!=meta['bytes'] or h.hexdigest()!=meta['sha256']:raise ValueError('file digest mismatch '+entry)

def recover(apk,checksum,apksigner,output):
    digest=check_apk(apk,checksum,apksigner)
    with zipfile.ZipFile(apk) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('duplicate APK entry')
        m=z.getinfo('assets/lena-manifest.tsv')
        if m.file_size>1024*1024:raise ValueError('manifest too large')
        lena=parse_manifest(z.read(m))
        if {n[len(LENA_PREFIX):] for n in names if n.startswith(LENA_PREFIX) and not n.endswith('/')}!=set(lena):raise ValueError('extra or missing Lena file')
        q4={'bytes':175116796,'sha256':Q4_HASH}
        output.mkdir(parents=True,exist_ok=False)
        try:
            for n,v in lena.items():extract(z,LENA_PREFIX+n,output/'lena'/'files'/n,v)
            extract(z,'assets/offline/phone-q4.onnx',output/'q4'/'files'/'phone-q4.onnx',q4)
            # Preserve raw source manifest. Do not manufacture missing licenses or NOTICE.
            (output/'legacy-lena-manifest.tsv').write_bytes(z.read(m))
            report={'apk_sha256':digest,'historical_signer':CERT,'lena_files':lena,'q4':q4,'model_bytes_recovered':True,'rights_review_required':True,'android_runtime_verified':False,'release_approved':False,'note':'Raw recovered bytes only. Add authentic upstream license/notice, exact vocab contract and provenance review before common signed pack assembly.'}
            (output/'recovery.json').write_text(json.dumps(report,indent=2)+'\n')
        except Exception:
            (output/'INCOMPLETE.txt').write_text('Do not use partial output.\n');raise
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['apk','checksum','apksigner','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=recover(a.apk,a.checksum,a.apksigner,a.output);print(json.dumps({'lena_files':len(r['lena_files']),'q4_bytes':r['q4']['bytes'],'release_approved':False}))
if __name__=='__main__':main()
