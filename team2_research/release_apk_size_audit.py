"""Read-only byte and size audit of fixed public research APK. No build or publishing."""
import collections,hashlib,json,pathlib,re,sys,tempfile,unittest,zipfile
from release_preflight import SOURCE,DIGEST
APK='SpeechLab-Lena-Lab-TEST.apk'
CAP=1024**3
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()
def group(n):
    parts=n.split('/')
    if len(parts)>=3 and parts[0]=='assets':return 'assets/'+parts[1]
    if len(parts)>=3 and parts[0]=='lib':return 'lib/'+parts[1]
    return parts[0] if len(parts)>1 else ('dex' if re.fullmatch(r'classes[0-9]*\.dex',n) else 'root')
def inventory(z):
    seen=set();groups=collections.defaultdict(lambda:[0,0,0]);entries=[]
    for m in z.infolist():
        assert m.filename not in seen,'duplicate ZIP entry'
        seen.add(m.filename)
        assert not m.filename.startswith('/') and '..' not in pathlib.PurePosixPath(m.filename).parts
        if m.is_dir():continue
        assert 0<=m.file_size<=CAP and 0<=m.compress_size<=CAP
        g=group(m.filename);v=groups[g];v[0]+=m.compress_size;v[1]+=m.file_size;v[2]+=1
        entries.append(dict(path=m.filename,compressed_bytes=m.compress_size,uncompressed_bytes=m.file_size))
    assert entries and sum(x['uncompressed_bytes'] for x in entries)<=3*CAP
    return dict(groups=[dict(group=k,compressed_bytes=v[0],uncompressed_bytes=v[1],entries=v[2]) for k,v in sorted(groups.items(),key=lambda x:-x[1][0])],largest=sorted(entries,key=lambda x:-x['compressed_bytes'])[:20],compressed_payload_bytes=sum(x['compressed_bytes'] for x in entries),uncompressed_payload_bytes=sum(x['uncompressed_bytes'] for x in entries))
def audit(archive):
    assert 0<archive.stat().st_size<=CAP and digest(archive)==DIGEST.split(':')[1],'artifact digest mismatch'
    with tempfile.TemporaryDirectory() as temp,zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        def small(name):
            m=z.getinfo(name);assert m.file_size<65536
            return z.read(m).decode('utf-8')
        assert small('SOURCE_COMMIT.txt').strip()==SOURCE
        sums=small('SHA256SUMS.txt').split()
        assert len(sums)==2 and re.fullmatch('[a-f0-9]{64}',sums[0]) and sums[1]==APK
        m=z.getinfo(APK);assert 0<m.file_size<=CAP
        p=pathlib.Path(temp)/APK
        with z.open(m) as f,p.open('wb') as out:
            for b in iter(lambda:f.read(1024**2),b''):out.write(b)
        assert p.stat().st_size==m.file_size and digest(p)==sums[0]
        with zipfile.ZipFile(p) as apk:report=inventory(apk)
        report.update(source_commit=SOURCE,apk_bytes=p.stat().st_size,apk_sha256=sums[0],outer_artifact_sha256=DIGEST,integrity_pass=True,release_eligible=False,scope='ZIP integrity and entry size only; no APK execution, production signer verification, device tests or redistribution approval')
        print(json.dumps(report,indent=2))
class Tests(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(group('assets/lena/model.onnx'),'assets/lena')
        self.assertEqual(group('lib/arm64-v8a/libx.so'),'lib/arm64-v8a')
        self.assertEqual(group('classes2.dex'),'dex')
    def test_inventory(self):
        import io
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:z.writestr('assets/lena/model.onnx',b'123')
        with zipfile.ZipFile(b) as z:self.assertEqual(inventory(z)['groups'][0]['compressed_bytes'],3)
if __name__=='__main__':
    if not unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    audit(pathlib.Path(sys.argv[1]))
