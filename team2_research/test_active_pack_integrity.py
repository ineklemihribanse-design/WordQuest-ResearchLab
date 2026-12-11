import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from active_pack_integrity import verify_payload

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'payload'
        self.root.mkdir()
        self.p = self.root/'model.bin'
        self.p.write_bytes(b'abc')
        self.files = {'model.bin': {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}
    def test_ok(self): self.assertTrue(verify_payload(self.root,self.files))
    def test_hash(self):
        self.p.write_bytes(b'xyz')
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_size(self):
        self.p.write_bytes(b'a')
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_missing(self):
        self.p.unlink()
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_extra(self):
        (self.root/'extra').touch()
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_symlink(self):
        self.p.unlink(); target=self.root.parent/'outside';target.write_bytes(b'abc');self.p.symlink_to(target)
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_dir_symlink(self):
        (self.root/'other').symlink_to(self.root.parent,target_is_directory=True)
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_fifo(self):
        self.p.unlink();os.mkfifo(self.p)
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_extra_dir(self):
        (self.root/'empty').mkdir()
        with self.assertRaises(ValueError): verify_payload(self.root,self.files)
    def test_nested(self):
        self.p.unlink(); (self.root/'nested').mkdir(); (self.root/'nested'/'model.bin').write_bytes(b'abc')
        self.assertTrue(verify_payload(self.root,{'nested/model.bin':self.files['model.bin']}))
    def test_root_link(self):
        link=self.root.parent/'link';link.symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(ValueError): verify_payload(link,self.files)

if __name__ == '__main__': unittest.main(verbosity=2)
