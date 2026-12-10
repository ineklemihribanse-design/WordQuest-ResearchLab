"""Local synthetic activation/rollback tests. No real model or production key."""
import hashlib,json,pathlib,tempfile,unittest,zipfile
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from model_pack_activation import activate,state
class ActivationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=pathlib.Path(self.tmp.name);self.store=self.base/'store'
        self.key=Ed25519PrivateKey.generate();self.root=self.store/'lena-tts'
    def pack(self,version,model=b'model fixture',tamper=False):
        files={'model.onnx':model,'NOTICE.txt':b'synthetic fixture'}
        m=dict(schema=1,engine='lena-tts',version=version,runtime='sherpa-test',abis=['arm64-v8a'],source_revision='a'*40,license_notice='NOTICE.txt',files={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in files.items()})
        raw=json.dumps(m,sort_keys=True).encode();sha=hashlib.sha256(raw).hexdigest()
        p=self.base/(sha+'.zip')
        with zipfile.ZipFile(p,'w') as z:
            z.writestr('manifest.json',raw);z.writestr('manifest.sig',self.key.sign(raw))
            for n,v in files.items():z.writestr(n,b'x'*len(v) if tamper and n=='model.onnx' else v)
        policy=dict(public_key=self.key.public_key().public_bytes_raw(),engine='lena-tts',min_version=1,runtime='sherpa-test',abi='arm64-v8a',expected_manifest_sha=sha)
        return p,policy
    def install(self,version,model=b'model fixture',smoke=None,tamper=False):
        p,policy=self.pack(version,model,tamper)
        return activate(p,self.store,policy,smoke or (lambda path,m:(path/'model.onnx').read_bytes()==model))
    def test_activate(self):
        result=self.install(1);self.assertEqual(result['status'],'activated');self.assertEqual(state(self.root)['version'],1)
    def test_upgrade_preserves_old_generation(self):
        old=self.install(1);new=self.install(2,b'new model')
        self.assertEqual(state(self.root)['version'],2)
        self.assertTrue((self.root/('pack-'+old['manifest_sha256'])/'model.onnx').exists())
        self.assertNotEqual(old['manifest_sha256'],new['manifest_sha256'])
    def test_failed_smoke_preserves_previous(self):
        self.install(1);old=state(self.root)
        with self.assertRaises(ValueError):self.install(2,smoke=lambda p,m:False)
        self.assertEqual(state(self.root),old)
        self.assertEqual(list(self.root.glob('.stage-*')),[])
    def test_tampered_preserves_previous(self):
        self.install(1);old=state(self.root)
        with self.assertRaises(ValueError):self.install(2,tamper=True)
        self.assertEqual(state(self.root),old)
    def test_reject_rollback(self):
        self.install(3)
        with self.assertRaises(ValueError):self.install(2)
        self.assertEqual(state(self.root)['version'],3)
    def test_idempotent(self):
        old=self.install(1);same=self.install(1)
        self.assertEqual(same['status'],'already_active');self.assertEqual(old['manifest_sha256'],same['manifest_sha256'])
    def test_version_reuse(self):
        self.install(1)
        with self.assertRaises(ValueError):self.install(1,b'other model')
    def test_smoke_exception(self):
        self.install(1);old=state(self.root)
        def broken(p,m):raise RuntimeError('load failed')
        with self.assertRaises(RuntimeError):self.install(2,smoke=broken)
        self.assertEqual(state(self.root),old)
    def test_smoke_modification(self):
        self.install(1);old=state(self.root)
        def modify(p,m):
            (p/'model.onnx').write_bytes(b'bad');return True
        with self.assertRaises(ValueError):self.install(2,smoke=modify)
        self.assertEqual(state(self.root),old)
    def test_smoke_added_file(self):
        self.install(1);old=state(self.root)
        def modify(p,m):
            (p/'unexpected.txt').write_text('x');return True
        with self.assertRaises(ValueError):self.install(2,smoke=modify)
        self.assertEqual(state(self.root),old)
if __name__=='__main__':unittest.main(verbosity=2)
