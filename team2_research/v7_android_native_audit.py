"""Audit official mobile AAR archives without executing native libraries or building an APK."""
import hashlib,json,pathlib,re,struct,tempfile,urllib.request,urllib.error,zipfile
PAGE=16384
CAP=256*1024**2
SHERPA='https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/'
ORT='https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar'
ASSETS=[
 ('sherpa-shared',SHERPA+'sherpa-onnx-2.0.4.aar',58117176,'1a0408dd0b315e20c2f7a340476c56e5581e923f44e0dc38e9f7750640905efc'),
 ('sherpa-static',SHERPA+'sherpa-onnx-static-link-onnxruntime-2.0.4.aar',42076452,'0a8a733aeec4da28f0a22375606ee1c7d8b9c7125babd707a9a0d4e3a3975087'),
 ('ort',ORT,None,None)]
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def checksum(url):
    # Maven Central does not always expose SHA-256 sidecars for older artifacts.
    # SHA-1 is transport-integrity evidence only; never approve deployment from it.
    for algo,length in [('sha256',64),('sha512',128),('sha1',40)]:
        try:
            with urllib.request.urlopen(url+'.'+algo,timeout=30) as r:
                value=r.read(1024).decode('ascii').split()[0].lower()
            assert re.fullmatch('[0-9a-f]{'+str(length)+'}',value)
            return algo,value
        except urllib.error.HTTPError as e:
            if e.code!=404:raise
    raise ValueError('no official checksum sidecar; no audit')
def acquire(work,name,url,size,expected):
    algo,expected=('sha256',expected) if expected else checksum(url)
    p=pathlib.Path(work)/(name+'.aar');h=hashlib.sha256();v=hashlib.new(algo);n=0
    with urllib.request.urlopen(url,timeout=90) as r,p.open('wb') as f:
        while True:
            b=r.read(1024**2)
            if not b:break
            n+=len(b);assert n<=CAP;h.update(b);v.update(b);f.write(b)
    assert (size is None or n==size) and v.hexdigest()==expected
    emit(event='native_package_verified',package=name,source=url,bytes=n,sha256=h.hexdigest(),official_checksum_algorithm=algo,official_checksum=expected,authenticity_gate=False,scope='static audit only; computed SHA256 is not a trusted release signature')
    return p
def elf_check(blob,abi):
    if abi not in ('arm64-v8a','x86_64'):return None
    assert len(blob)>=64 and blob[:6]==b'\x7fELF\x02\x01'
    typ,machine=struct.unpack_from('<HH',blob,16)
    assert typ==3 and machine=={'arm64-v8a':183,'x86_64':62}[abi]
    phoff=struct.unpack_from('<Q',blob,32)[0]
    phsize,phnum=struct.unpack_from('<HH',blob,54)
    assert phsize>=56 and 0<phnum<=1024 and phoff+phsize*phnum<=len(blob)
    loads=[]
    for i in range(phnum):
        typ,flags,off,va,pa,fs,ms,alignment=struct.unpack_from('<IIQQQQQQ',blob,phoff+i*phsize)
        if typ==1:
            assert off+fs<=len(blob) and fs<=ms
            loads.append(alignment>=PAGE and alignment&(alignment-1)==0 and va%PAGE==off%PAGE)
    assert loads
    return all(loads)
def inventory(path,name):
    out={}
    with zipfile.ZipFile(path) as z:
        members=[m for m in z.infolist() if re.fullmatch(r'jni/(arm64-v8a|armeabi-v7a|x86|x86_64)/[A-Za-z0-9_.+-]+\.so',m.filename)]
        assert members and sum(m.file_size for m in members)<=1024**3
        for m in members:
            assert 0<m.file_size<=CAP and m.filename not in out
            b=z.read(m);abi=m.filename.split('/')[1]
            out[m.filename]=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),aligned_16k=elf_check(b,abi))
    emit(event='native_inventory',package=name,libraries=out,all_64bit_aligned=all(x['aligned_16k'] is not False for x in out.values()))
    assert any(k.startswith('jni/arm64-v8a/') for k in out)
    return out
def run(work):
    packages={}
    for n,u,s,h in ASSETS:
        packages[n]=inventory(acquire(work,n,u,s,h),n)
    for n in ('sherpa-shared','sherpa-static'):
        a,b=packages[n],packages['ort']
        common=sorted(a.keys()&b.keys());conflicts=[k for k in common if a[k]['sha256']!=b[k]['sha256']]
        bad=[k for pack in (a,b) for k,v in pack.items() if v['aligned_16k'] is False]
        emit(experiment='v7_native_aar_'+n,shared_paths=common,conflicting_paths=conflicts,unaligned_64bit=bad,static_asset_gate_pass=not conflicts and not bad,scope='AAR inventory only; transitive existing app dependencies, JNI symbols, Android packaging and device load remain untested',release_eligible=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
