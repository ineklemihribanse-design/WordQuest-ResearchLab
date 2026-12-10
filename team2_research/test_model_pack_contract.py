"""Synthetic signed pack regression suite; ephemeral test keys only."""
import hashlib,json,pathlib,tempfile,unittest,zipfile
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from model_pack_contract import verify
class PackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.p=pathlib.Path(self.tmp.name)/'pack.zip'
        self.key=Ed25519PrivateKey.generate();self.pub=self.key.public_key().public_bytes_raw()
        self.files={'model.onnx':b'synthetic bytes, not a real graph','NOTICE.txt':b'test fixture only'}
        self.m=dict(schema=1,engine='lena-tts',version=3,runtime='sherpa-test',abis=['arm64-v8a'],source_revision='a'*40,license_notice='NOTICE.txt',files={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in self.files.items()})
    def write(self,extra=None,signature=None):
        raw=json.dumps(self.m,sort_keys=True).encode()
        with zipfile.ZipFile(self.p,'w') as z:
            z.writestr('manifest.json',raw);z.writestr('manifest.sig',self.key.sign(raw) if signature is None else signature)
            for n,v in self.files.items():z.writestr(n,v)
            if extra:z.writestr(*extra)
        self.sha=hashlib.sha256(raw).hexdigest()
    def check(self,**kw):
        args=dict(archive=self.p,public_key=self.pub,engine='lena-tts',min_version=3,runtime='sherpa-test',abi='arm64-v8a',expected_manifest_sha=self.sha);args.update(kw)
        return verify(**args)
    def test_valid(self):
        self.write();self.assertEqual(self.check()['version'],3)
    def test_tamper(self):
        self.files['model.onnx']=b'x'*len(self.files['model.onnx']);self.write()
        with self.assertRaises(ValueError):self.check()
    def test_bad_signature(self):
        self.write(signature=b'0'*64)
        from cryptography.exceptions import InvalidSignature
        with self.assertRaises(InvalidSignature):self.check()
    def test_rollback(self):
        self.write()
        with self.assertRaises(ValueError):self.check(min_version=4)
    def test_wrong_abi(self):
        self.write()
        with self.assertRaises(ValueError):self.check(abi='x86_64')
    def test_wrong_engine(self):
        self.write()
        with self.assertRaises(ValueError):self.check(engine='grammarlab')
    def test_wrong_runtime(self):
        self.write()
        with self.assertRaises(ValueError):self.check(runtime='other')
    def test_wrong_pin(self):
        self.write()
        with self.assertRaises(ValueError):self.check(expected_manifest_sha='0'*64)
    def test_unlisted(self):
        self.write(extra=('surprise.txt',b'x'))
        with self.assertRaises(ValueError):self.check()
    def test_traversal(self):
        self.write(extra=('../escape',b'x'))
        with self.assertRaises(ValueError):self.check()
    def test_executable(self):
        self.files['plugin.so']=b'x';self.m['files']['plugin.so']=dict(bytes=1,sha256=hashlib.sha256(b'x').hexdigest());self.write()
        with self.assertRaises(ValueError):self.check()
    def test_notice(self):
        self.m['license_notice']='absent.txt';self.write()
        with self.assertRaises(ValueError):self.check()
if __name__=='__main__':unittest.main(verbosity=2)
