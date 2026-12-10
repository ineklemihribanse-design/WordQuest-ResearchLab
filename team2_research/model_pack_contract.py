"""Research reference for signed, independently installable model packs.
Not an Android implementation. No production key, network, model distribution or APK build.
"""
import hashlib,json,pathlib,re,stat,zipfile
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
MAX_MANIFEST=256*1024
MAX_FILES=1200
MAX_PACK=600*1024**2
ENGINES={'lena-tts','speechlab-asr','speechlab-phoneme','grammarlab'}
HEX=re.compile(r'[0-9a-f]{64}')
SAFE=re.compile(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,239}')
def reject_duplicates(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError('duplicate manifest key')
        result[k]=v
    return result
def require(ok,msg):
    if not ok:raise ValueError(msg)
def safe(name):
    return isinstance(name,str) and SAFE.fullmatch(name) is not None and all(p not in ('','.','..') for p in name.split('/'))
def verify(archive,public_key,engine,min_version,runtime,abi,expected_manifest_sha):
    """Return verified manifest, never install. Trust inputs must come from pinned app policy."""
    require(engine in ENGINES and type(min_version) is int and min_version>=1,'invalid policy')
    require(isinstance(expected_manifest_sha,str) and HEX.fullmatch(expected_manifest_sha),'missing pinned manifest digest')
    require(pathlib.Path(archive).stat().st_size<=MAX_PACK,'archive too large')
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist();names=[m.filename for m in entries]
        require(2<len(entries)<=MAX_FILES+2 and len(names)==len(set(names)),'invalid archive inventory')
        require(all(safe(m.filename) and not m.is_dir() and not m.flag_bits&1 and stat.S_IFMT(m.external_attr>>16) in (0,stat.S_IFREG) for m in entries),'unsafe archive entry')
        require(sum(m.file_size for m in entries)<=MAX_PACK,'expanded size budget exceeded')
        require('manifest.json' in names and 'manifest.sig' in names,'missing signature')
        require(0<z.getinfo('manifest.json').file_size<=MAX_MANIFEST and z.getinfo('manifest.sig').file_size==64,'manifest size')
        raw=z.read('manifest.json')
        require(hashlib.sha256(raw).hexdigest()==expected_manifest_sha,'manifest not pinned')
        Ed25519PublicKey.from_public_bytes(public_key).verify(z.read('manifest.sig'),raw)
        m=json.loads(raw.decode('utf-8'),object_pairs_hook=reject_duplicates,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
        require(isinstance(m,dict) and set(m)=={'schema','engine','version','runtime','abis','source_revision','license_notice','files'},'manifest schema')
        require(type(m['schema']) is int and m['schema']==1 and m['engine']==engine and type(m['version']) is int and m['version']>=min_version,'engine or rollback')
        require(m['runtime']==runtime and isinstance(m['abis'],list) and abi in m['abis'] and all(x in ('arm64-v8a','x86_64') for x in m['abis']),'runtime mismatch')
        require(isinstance(m['source_revision'],str) and re.fullmatch(r'[0-9a-f]{40,64}',m['source_revision']),'source provenance missing')
        files=m['files'];require(isinstance(files,dict) and 0<len(files)<=MAX_FILES,'bad files')
        require(set(names)==set(files)|{'manifest.json','manifest.sig'} and not {'manifest.json','manifest.sig'}&set(files),'unlisted file')
        require(m['license_notice'] in files and m['license_notice'].endswith('.txt'),'license notice missing')
        require(all(safe(n) and not n.lower().endswith(('.so','.dex','.apk','.jar','.exe','.py','.sh')) for n in files),'executable payload forbidden')
        for n,info in files.items():
            require(isinstance(info,dict) and set(info)=={'bytes','sha256'} and type(info['bytes']) is int and 0<info['bytes']<=MAX_PACK and isinstance(info['sha256'],str) and HEX.fullmatch(info['sha256']),'bad file metadata')
            require(z.getinfo(n).file_size==info['bytes'],'file length mismatch')
            h=hashlib.sha256();size=0
            with z.open(n) as f:
                for block in iter(lambda:f.read(1024**2),b''):
                    size+=len(block);require(size<=info['bytes'],'expanded entry mismatch');h.update(block)
            require(size==info['bytes'] and h.hexdigest()==info['sha256'],'file hash mismatch')
        return m
