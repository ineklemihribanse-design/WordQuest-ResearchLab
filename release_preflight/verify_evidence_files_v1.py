"""B5: verify content-addressed evidence files, not truth of the observations."""
import argparse, hashlib, json, re, tempfile, unittest
from pathlib import Path

MAX_FILE = 32 * 1024 * 1024
MAX_TOTAL = 512 * 1024 * 1024

def verify_files(report, root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('evidence root must be a directory')
    required = set()
    def add(value):
        if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
            raise ValueError('invalid evidence digest')
        required.add(value)
    for device in report['devices']:
        for domain in device['migration'].values():
            add(domain['before']); add(domain['after'])
        for scenario in device['scenarios'].values():
            add(scenario['evidence_sha256'])
    for delta in report['direct_deltas']:
        add(delta['evidence_sha256'])
    total = 0
    for digest in sorted(required):
        file = root / digest
        if file.is_symlink() or not file.is_file() or file.resolve().parent != root:
            raise ValueError('missing or unsafe evidence file: ' + digest)
        size = file.stat().st_size
        if not 0 < size <= MAX_FILE or total + size > MAX_TOTAL:
            raise ValueError('evidence size limit exceeded')
        with file.open('rb') as f:
            h = hashlib.sha256(); count = 0
            for chunk in iter(lambda: f.read(65536), b''):
                count += len(chunk)
                if count > size:
                    raise ValueError('evidence file changed during read')
                h.update(chunk)
        if count != size or h.hexdigest() != digest:
            raise ValueError('evidence digest mismatch: ' + digest)
        total += size
    if not required:
        raise ValueError('no evidence files')
    return dict(evidence_files_verified=len(required), evidence_bytes=total,
                physical_execution_independently_verified=False, release_approved=False)

class Tests(unittest.TestCase):
    def test_content(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); data = b'redacted synthetic evidence'; digest = hashlib.sha256(data).hexdigest()
            path = root / digest; path.write_bytes(data)
            report = dict(devices=[dict(migration={'words':dict(before=digest,after=digest)}, scenarios={'replay':dict(evidence_sha256=digest)})], direct_deltas=[dict(evidence_sha256=digest)])
            self.assertEqual(verify_files(report, root)['evidence_files_verified'], 1)
            path.write_bytes(b'tampered')
            with self.assertRaises(ValueError): verify_files(report, root)
            path.unlink()
            with self.assertRaises(ValueError): verify_files(report, root)
            target = root / 'other'; target.write_bytes(data); path.symlink_to(target)
            with self.assertRaises(ValueError): verify_files(report, root)
            path.unlink(); path.write_bytes(b'')
            with self.assertRaises(ValueError): verify_files(report, root)
            path.write_bytes(data); report['direct_deltas'][0]['evidence_sha256']='../other'
            with self.assertRaises(ValueError): verify_files(report, root)
    def test_empty(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError): verify_files(dict(devices=[],direct_deltas=[]), td)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--selftest',action='store_true'); p.add_argument('--report',type=Path); p.add_argument('--evidence-root',type=Path); a=p.parse_args()
    if a.selftest:
        if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful(): raise SystemExit(1)
    else:
        if not a.report or not a.evidence_root: p.error('report and evidence root required')
        print(json.dumps(verify_files(json.loads(a.report.read_text()), a.evidence_root),indent=2))
