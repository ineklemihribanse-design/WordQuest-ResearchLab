"""Signed synthetic packs; no actual models, device or production keys."""
import hashlib,json,tempfile,unittest,zipfile
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from model_pack_activation import activate,state

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name); self.store=self.base/'store'; self.root=self.store/'lena-tts'
        self.key=Ed25519PrivateKey.generate()
    def install(self,version=1,smoke=lambda p,m:True):
        files={'model.onnx':b'fixture model','NOTICE.txt':b'test only'}
        manifest=dict(schema=1,engine='lena-tts',version=version,runtime='test',abis=['arm64-v8a'],source_revision='a'*40,license_notice='NOTICE.txt',files={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in files.items()})
        raw=json.dumps(manifest,sort_keys=True).encode(); digest=hashlib.sha256(raw).hexdigest(); archive=self.base/'candidate.zip'
        with zipfile.ZipFile(archive,'w') as z:
            z.writestr('manifest.json',raw); z.writestr('manifest.sig',self.key.sign(raw))
            for n,v in files.items(): z.writestr(n,v)
        return activate(archive,self.store,dict(public_key=self.key.public_key().public_bytes_raw(),engine='lena-tts',min_version=1,runtime='test',abi='arm64-v8a',expected_manifest_sha=digest),smoke)
    def active(self):
        old=self.install(); return self.root/('pack-'+old['manifest_sha256']),state(self.root)
    def test_intact_repeat(self):
        self.install(); self.assertEqual(self.install()['status'],'already_active')
    def test_corrupt_repeat(self):
        p,old=self.active(); (p/'model.onnx').write_bytes(b'broken model!')
        with self.assertRaises(ValueError): self.install()
        self.assertEqual(state(self.root),old)
    def test_missing_repeat(self):
        p,old=self.active(); (p/'model.onnx').unlink()
        with self.assertRaises(ValueError): self.install()
        self.assertEqual(state(self.root),old)
    def test_extra_repeat(self):
        p,old=self.active(); (p/'extra').touch()
        with self.assertRaises(ValueError): self.install()
        self.assertEqual(state(self.root),old)
    def test_valid_upgrade(self):
        self.install(); self.install(2); self.assertEqual(state(self.root)['version'],2)
    def test_rollback_rejected(self):
        self.install(2)
        with self.assertRaises(ValueError): self.install(1)
        self.assertEqual(state(self.root)['version'],2)
    def test_smoke_symlink_rejected(self):
        _,old=self.active(); external=self.base/'external'; external.write_bytes(b'fixture model')
        def smoke(p,m):
            (p/'model.onnx').unlink(); (p/'model.onnx').symlink_to(external); return True
        with self.assertRaises(ValueError): self.install(2,smoke)
        self.assertEqual(state(self.root),old)
    def test_smoke_extra_dir_rejected(self):
        _,old=self.active()
        def smoke(p,m): (p/'empty').mkdir(); return True
        with self.assertRaises(ValueError): self.install(2,smoke)
        self.assertEqual(state(self.root),old)
    def test_failed_smoke_preserves_pointer(self):
        _,old=self.active()
        with self.assertRaises(ValueError): self.install(2,lambda p,m:False)
        self.assertEqual(state(self.root),old)

if __name__=='__main__': unittest.main(verbosity=2)
