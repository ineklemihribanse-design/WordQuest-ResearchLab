"""Validate the exact owner-reported Kokoro/Whisper QA inputs, without signing or publishing."""
import argparse, hashlib, json, re, stat, struct, zipfile
from pathlib import Path
from assemble_model_pack import valid
PINS = {
    'kokoro': ('f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b', 362, 384088981, '62ccf6af62216eee0630c713ec845fecb1fa4efc4536c863edd3c7b720908cb7', '4a9e76c173b5b1475f9f6e2e51a55093e234bf663c0be66594cbcf600b6cef2d'),
    'whisper': ('82b7b722c6c5a1a0da4b448bcd07de13be0a3601', 4, 160625912, '6500749c0cd3dfa7edf5e1dc8965e04e4e3ab8fbbb77d40ed2b25649b1d4be28', '0669e554bb018d92a9527b5ab0f1f4042c2fa4db5a747e955030854f2bc3fab5'),
}
AAR_SHA = '4c766e2e74c9d33d595338c21fe3b305c73ba45d47e96a235675c33142a2ec50'

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def require(ok, message):
    if not ok: raise ValueError(message)

def check_pack(asset, payload, manifest, pin):
    revision, count, size, zip_sha, manifest_sha = pin
    require(payload.stat().st_size <= 660*1024**2 and manifest.stat().st_size <= 8*1024**2, 'input size')
    require(sha(payload)==zip_sha and sha(manifest)==manifest_sha, asset+' report digest mismatch')
    raw=manifest.read_bytes()
    require(raw.endswith(b'\n') and b'\r' not in raw, 'manifest encoding')
    lines=raw.decode('utf-8').split('\n')[:-1]
    require(lines[:3]==['WQ-MODEL-PACK-1','asset\t'+asset,'revision\t'+revision], 'manifest identity')
    entries={}
    for line in lines[3:]:
        fields=line.split('\t'); require(len(fields)==3, 'manifest fields')
        n,s,h=fields
        require(valid(n) and n not in entries and re.fullmatch(r'[0-9]{1,10}',s) and re.fullmatch(r'[a-f0-9]{64}',h), 'manifest entry')
        entries[n]=(int(s),h)
    require(len(entries)==count and sum(x[0] for x in entries.values())==size and entries.get('NOTICE.txt',(0,''))[0]>0, 'manifest inventory')
    with zipfile.ZipFile(payload) as z:
        require(len(z.infolist())==count and set(z.namelist())==set(entries), 'ZIP inventory')
        for i in z.infolist():
            n=i.filename; s,h=entries[n]
            require(not i.is_dir() and not stat.S_ISLNK(i.external_attr>>16) and not i.flag_bits&1 and i.file_size==s, 'ZIP entry')
            with z.open(i) as f: require(hashlib.file_digest(f,'sha256').hexdigest()==h, 'payload mismatch '+n)
    return {'asset':asset,'files':count,'bytes':size,'payload_sha256':zip_sha,'manifest_sha256':manifest_sha}

def elf_alignment(b):
    require(len(b)>=64 and b[:4]==b'\x7fELF' and b[5]==1,'little-endian ELF required')
    if b[4]==2:
        offset=struct.unpack_from('<Q',b,32)[0]; entsize,count=struct.unpack_from('<HH',b,54); fmt='<IIQQQQQQ'; idx=(2,3,7)
    elif b[4]==1:
        offset=struct.unpack_from('<I',b,28)[0]; entsize,count=struct.unpack_from('<HH',b,42); fmt='<IIIIIIII'; idx=(1,2,7)
    else: raise ValueError('ELF class')
    require(0<count<=1024 and entsize>=struct.calcsize(fmt) and offset+entsize*count<=len(b),'ELF table')
    loads=[]
    for i in range(count):
        row=struct.unpack_from(fmt,b,offset+i*entsize)
        if row[0]==1:
            off,addr,align=(row[j] for j in idx); loads.append(align>=16384 and align&(align-1)==0 and off%16384==addr%16384)
    require(bool(loads),'ELF without PT_LOAD')
    return all(loads)

def check_aar(aar):
    require(aar.stat().st_size<=650*1024**2 and sha(aar)==AAR_SHA,'Sherpa AAR identity')
    result={}
    with zipfile.ZipFile(aar) as z:
        require(len(z.namelist())==len(set(z.namelist())),'duplicate AAR entries')
        require('classes.jar' in z.namelist(),'missing classes.jar')
        for i in z.infolist():
            n=i.filename
            if n.startswith('jni/') and n.endswith('.so'):
                require(valid(n) and i.file_size<=256*1024**2 and not stat.S_ISLNK(i.external_attr>>16),'unsafe native entry')
                b=z.read(i); result[n]={'sha256':hashlib.sha256(b).hexdigest(),'elf_16k_load_alignment':elf_alignment(b)}
    abis=sorted({n.split('/')[1] for n in result})
    require('arm64-v8a' in abis,'arm64 missing')
    for n in ['libonnxruntime.so','libsherpa-onnx-jni.so']: require('jni/arm64-v8a/'+n in result,'missing arm64 '+n)
    return {'abis':abis,'native_files':result,'arm64_elf_16k_pass':all(v['elf_16k_load_alignment'] for n,v in result.items() if n.startswith('jni/arm64-v8a/'))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['kokoro-zip','kokoro-manifest','whisper-zip','whisper-manifest','sherpa-aar']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args(); out={'packs':[check_pack('kokoro',a.kokoro_zip,a.kokoro_manifest,PINS['kokoro']),check_pack('whisper',a.whisper_zip,a.whisper_manifest,PINS['whisper'])],'sherpa':check_aar(a.sherpa_aar),'report_bytes_verified':True,'apk_alignment_verified':False,'android_runtime_verified':False,'rights_approved':False,'release_approved':False}
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
