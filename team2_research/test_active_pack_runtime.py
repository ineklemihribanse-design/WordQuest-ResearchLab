"""Synthetic signed model runtime ingress tests; no model inference."""
import unittest
from test_active_pack_integration import Tests as Fixture
from active_pack_runtime import with_verified_active


class RuntimeTests(Fixture):
    def access(self, callback):
        old = self.install()
        # The existing fixture writes the signed candidate archive at this path.
        # Build matching policy from the installed generation.
        policy = dict(public_key=self.key.public_key().public_bytes_raw(),
                      engine='lena-tts', min_version=1, runtime='test',
                      abi='arm64-v8a', expected_manifest_sha=old['manifest_sha256'])
        return self.base/'candidate.zip', policy, callback

    def test_runtime_valid(self):
        archive, policy, callback = self.access(lambda p,m: (p/'model.onnx').read_bytes())
        self.assertEqual(with_verified_active(archive,self.store,policy,callback),b'fixture model')

    def test_runtime_corrupt(self):
        archive,policy,_ = self.access(None)
        p = self.root/('pack-'+policy['expected_manifest_sha'])/'model.onnx'
        p.write_bytes(b'broken model!')
        with self.assertRaises(ValueError):
            with_verified_active(archive,self.store,policy,lambda *a:self.fail('callback ran'))

    def test_runtime_missing(self):
        archive,policy,_ = self.access(None)
        (self.root/('pack-'+policy['expected_manifest_sha'])/'model.onnx').unlink()
        with self.assertRaises(ValueError):
            with_verified_active(archive,self.store,policy,lambda *a:self.fail('callback ran'))

    def test_runtime_wrong_pin(self):
        archive,policy,_ = self.access(None)
        policy['expected_manifest_sha']='0'*64
        with self.assertRaises(ValueError):
            with_verified_active(archive,self.store,policy,lambda *a:self.fail('callback ran'))

    def test_runtime_wrong_abi(self):
        archive,policy,_ = self.access(None)
        policy['abi']='x86_64'
        with self.assertRaises(ValueError):
            with_verified_active(archive,self.store,policy,lambda *a:self.fail('callback ran'))

    def test_runtime_no_active(self):
        archive,policy,_ = self.access(None)
        (self.root/'active.json').unlink()
        with self.assertRaises(ValueError):
            with_verified_active(archive,self.store,policy,lambda *a:self.fail('callback ran'))

    def test_runtime_callback_exception(self):
        archive,policy,_ = self.access(None)
        def fail(*a): raise RuntimeError('fixture failure')
        with self.assertRaises(RuntimeError):
            with_verified_active(archive,self.store,policy,fail)
        self.assertEqual(with_verified_active(archive,self.store,policy,lambda p,m:m['version']),1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
