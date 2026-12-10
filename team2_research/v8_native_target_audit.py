"""V8 target-ABI dependency audit. Static analysis only, never load native code."""
import hashlib,pathlib,re,subprocess,tempfile,zipfile
from v7_android_native_audit import ASSETS,acquire,inventory,emit,CAP
TARGETS=('arm64-v8a','x86_64')
# Android platform libraries are classified, not presumed verified for a given API.
PLATFORM={'libc.so','libm.so','libdl.so','liblog.so','libandroid.so','libz.so','libjnigraphics.so','libOpenSLES.so','libaaudio.so','libatomic.so','libstdc++.so','libgcc.so','libEGL.so','libGLESv2.so'}
def elf_details(path):
    def run(flag):
        return subprocess.run(['readelf',flag,'--wide',str(path)],check=True,capture_output=True,text=True,timeout=30).stdout
    dynamic=run('-d')
    needed=sorted(set(re.findall(r'\(NEEDED\).*?\[([^\]]+)\]',dynamic)))
    names=re.findall(r'\(SONAME\).*?\[([^\]]+)\]',dynamic)
    assert len(names)<=1
    exports=set();imports=set()
    for line in run('--dyn-syms').splitlines():
        parts=line.split()
        if len(parts)<8 or not parts[0].endswith(':') or not parts[0][:-1].isdigit():continue
        _,_,_,kind,bind,vis,ndx,name=parts[:8]
        if bind not in ('GLOBAL','WEAK') or vis not in ('DEFAULT','PROTECTED'):continue
        # Preserve version suffixes; report names with version separately if needed.
        if ndx=='UND' and bind=='GLOBAL':imports.add(name.split('@')[0])
        elif ndx!='UND':exports.add(name.split('@')[0])
    return dict(needed=needed,soname=names[0] if names else path.name,exports=exports,imports=imports)
def run(work):
    root=pathlib.Path(work);packs={}
    for name,url,size,sha in ASSETS:
        p=acquire(root,name,url,size,sha)
        inv=inventory(p,name);details={}
        with zipfile.ZipFile(p) as z:
            for key,info in inv.items():
                abi,lib=key.split('/')[1:]
                if abi not in TARGETS:continue
                dest=root/name/abi/lib;dest.parent.mkdir(parents=True,exist_ok=True)
                b=z.read(key);assert len(b)<=CAP and hashlib.sha256(b).hexdigest()==info['sha256']
                dest.write_bytes(b);details[key]={**info,**elf_details(dest)}
        packs[name]=details
    for choice in ('sherpa-shared','sherpa-static'):
        for abi in TARGETS:
            a={k.split('/')[-1]:v for k,v in packs[choice].items() if k.startswith('jni/'+abi+'/')}
            b={k.split('/')[-1]:v for k,v in packs['ort'].items() if k.startswith('jni/'+abi+'/')}
            assert a and b
            collisions=sorted(k for k in a.keys()&b.keys() if a[k]['sha256']!=b[k]['sha256'])
            merged={**a,**b};sonames={}
            for k,v in merged.items():sonames.setdefault(v['soname'],[]).append(k)
            ambiguous={k:v for k,v in sonames.items() if len(v)>1}
            external=sorted({d for v in merged.values() for d in v['needed'] if d not in merged and d not in sonames and d not in PLATFORM})
            edges={k:v['needed'] for k,v in merged.items()}
            aligned=all(v['aligned_16k'] is True for v in merged.values())
            emit(experiment='v8_native_target_abi',sherpa=choice,abi=abi,collisions=collisions,ambiguous_sonames=ambiguous,external_nonplatform=external,needed=edges,aligned_16k=aligned,static_candidate=not collisions and not ambiguous and not external and aligned,scope='target ABI AAR only; platform API symbols, transitive dependencies, signatures, packaging and device runtime remain unverified',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
