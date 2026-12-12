"""Read-only verification of five existing WQD1-gzip delta artifact sets.
This checks files, not whether a decoder actually produced the reconstructed APK.
"""
import argparse
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest_file(root, name, expected, size=None):
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', name) and name not in ('.', '..'), 'unsafe name')
    require(isinstance(expected, str) and re.fullmatch(r'[a-f0-9]{64}', expected), 'bad digest')
    p = root / name
    require(not p.is_symlink() and p.is_file(), 'missing or unsafe file: ' + name)
    require(size is None or p.stat().st_size == size, 'size mismatch: ' + name)
    with p.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    require(actual == expected, 'digest mismatch: ' + name)
    return p.stat().st_size


def verify(manifest, root, expected_code, expected_sha):
    root = Path(root).resolve(strict=True)
    require(type(expected_code) is int and expected_code > 266, 'unauthorized target code')
    require(manifest['versionCode'] == expected_code and manifest['sha256'] == expected_sha, 'target identity mismatch')
    size = manifest['sizeBytes']
    require(type(size) is int and size > 0, 'bad target size')
    digest_file(root, 'WordQuestAI.apk', expected_sha, size)
    entries = manifest['deltas']
    require(isinstance(entries, list) and len(entries) == 5, 'five deltas required')
    seen = set()
    for p in entries:
        base = p['fromVersionCode']
        require(type(base) is int and 0 < base < expected_code and base not in seen, 'bad or duplicate base code')
        seen.add(base)
        require(p['format'] == 'WQD1-gzip' and p['toVersionCode'] == expected_code, 'wrong format or destination')
        name = f'WordQuestAI-{base}-to-{expected_code}.wqd.gz'
        require(p['file'] == name and p['targetSha256'] == expected_sha and p['targetSizeBytes'] == size, 'delta target mismatch')
        patch_size = p['sizeBytes']
        require(type(patch_size) is int and 0 < patch_size < size * .85, 'delta size policy')
        require(p['baseSha256'] != expected_sha, 'base identical to target')
        digest_file(root, f'base-{base}.apk', p['baseSha256'])
        digest_file(root, name, p['sha256'], patch_size)
        digest_file(root, f'reconstructed-{base}.apk', expected_sha, size)
    return dict(files_verified=16, deltas=5, target_sha256=expected_sha, decoder_execution_verified=False, release_approved=False)


class Tests(unittest.TestCase):
    def test_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = b'target' * 100
            sha = hashlib.sha256(target).hexdigest()
            (root / 'WordQuestAI.apk').write_bytes(target)
            m = dict(versionCode=300, sha256=sha, sizeBytes=len(target), deltas=[])
            for base in range(262, 267):
                old = str(base).encode() * 100
                patch = b'fake synthetic patch ' + str(base).encode()
                name = f'WordQuestAI-{base}-to-300.wqd.gz'
                (root / f'base-{base}.apk').write_bytes(old)
                (root / name).write_bytes(patch)
                (root / f'reconstructed-{base}.apk').write_bytes(target)
                m['deltas'].append(dict(fromVersionCode=base,toVersionCode=300,format='WQD1-gzip',file=name,targetSha256=sha,targetSizeBytes=len(target),sizeBytes=len(patch),baseSha256=hashlib.sha256(old).hexdigest(),sha256=hashlib.sha256(patch).hexdigest()))
            self.assertEqual(verify(m, root, 300, sha)['files_verified'], 16)
            self.assertFalse(verify(m, root, 300, sha)['decoder_execution_verified'])
            for name in ['base-262.apk', 'WordQuestAI-263-to-300.wqd.gz', 'reconstructed-264.apk', 'WordQuestAI.apk']:
                p = root / name; original = p.read_bytes(); p.write_bytes(b'wrong')
                with self.assertRaises(ValueError): verify(m, root, 300, sha)
                p.write_bytes(original)
            with self.assertRaises(ValueError): verify(m, root, 301, sha)
            m['deltas'][1]['fromVersionCode'] = 262
            with self.assertRaises(ValueError): verify(m, root, 300, sha)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--expected-code', type=int)
    p.add_argument('--expected-sha')
    a = p.parse_args()
    if a.selftest:
        if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful(): raise SystemExit(1)
    else:
        if not all((a.manifest, a.root, a.expected_code, a.expected_sha)): p.error('manifest, root, authorized code and actual target digest required')
        print(json.dumps(verify(json.loads(a.manifest.read_text()), a.root, a.expected_code, a.expected_sha), indent=2))
