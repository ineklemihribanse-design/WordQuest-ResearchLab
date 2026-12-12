"""B3/B5 evidence consistency gate. Never authorizes publication or substitutes for real tests."""
import argparse, hashlib, json, re, unittest
from pathlib import Path

CERT = '29f9449cef86e511bb8256ca1db58580ff88dd1badd034ff79b81c6df662bce6'
PACKAGE = 'com.kelimebulmacasi.a1.practice.fresh'
SCENARIOS = set('permission_denied late_permission silence clipped noise short_take sample_cap timeout cancel_finish background profile_switch repeated_tap offline low_ram us_uk replay lena_draft lena_ipc arena navigation rotation'.split())
DATA = set('profile folders words progress settings history'.split())

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def hexhash(value, n=64):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{%d}' % n, value) is not None

def positive_int(v):
    return type(v) is int and v > 0

def verify(report, structural, source, apk_sha):
    require(hexhash(source, 40) and hexhash(apk_sha), 'invalid pinned source or APK digest')
    require(structural.get('structural_gate_passed') is True and structural.get('baseline') is False, 'candidate structural gate required')
    require(structural.get('apk_sha256') == apk_sha and structural.get('signer_sha256') == CERT and structural.get('package') == PACKAGE and structural.get('debuggable') is False, 'candidate APK identity mismatch')
    code = structural.get('version_code')
    require(positive_int(code) and code > 266 and structural.get('version_policy_passed') is True, 'candidate version invalid')
    require(structural.get('pronunciation_assets', {}).get('archive_header_and_storage_gate_passed') is True, 'pronunciation asset evidence missing')
    require(report.get('source') == source and report.get('apk_sha256') == apk_sha, 'stale device report')
    devices = report.get('devices', [])
    require(isinstance(devices, list) and len(devices) == 2 and {d.get('role') for d in devices} == {'phone', 'tablet'}, 'both device roles required')
    ids = set()
    for d in devices:
        require(d.get('kind') == 'physical' and d.get('apk_sha256') == apk_sha, 'not exact physical-device test')
        ident = d.get('device_id')
        require(isinstance(ident, str) and bool(ident.strip()) and ident not in ids, 'distinct pseudonymous device IDs required')
        ids.add(ident)
        require(isinstance(d.get('os'), str) and bool(d['os'].strip()), 'OS evidence missing')
        old = d.get('installed_before_code')
        require(positive_int(old) and old < code and d.get('installed_after_code') == code and d.get('in_place') is True and d.get('uninstalled_or_cleared') is False, 'unsafe or unverified upgrade')
        migration = d.get('migration', {})
        require(set(migration) == DATA, 'migration domains missing')
        for k, x in migration.items():
            require(hexhash(x.get('before')) and x.get('before') == x.get('after') and x.get('checked') is True, 'data mismatch: ' + k)
        checks = d.get('scenarios', {})
        require(set(checks) == SCENARIOS, 'device scenarios incomplete')
        for k, x in checks.items():
            require(x.get('status') == 'PASS' and isinstance(x.get('observed'), str) and bool(x['observed'].strip()) and hexhash(x.get('evidence_sha256')), 'missing or failed scenario: ' + k)
    deltas = report.get('direct_deltas', [])
    require(isinstance(deltas, list) and len(deltas) == 5, 'five direct delta reports required')
    seen = set()
    for d in deltas:
        old = d.get('base_code')
        require(positive_int(old) and old < code and old not in seen, 'invalid or duplicate delta base')
        seen.add(old)
        require(hexhash(d.get('base_sha256')) and d.get('base_sha256') != apk_sha and hexhash(d.get('delta_sha256')) and d.get('reconstructed_sha256') == apk_sha and d.get('status') == 'PASS' and hexhash(d.get('evidence_sha256')), 'delta evidence incomplete')
    return dict(evidence_fields_consistent=True, devices=2, scenarios_per_device=len(SCENARIOS), migration_domains_per_device=len(DATA), direct_deltas=5, physical_execution_independently_verified=False, release_approved=False)

class Tests(unittest.TestCase):
    def fixture(self):
        sha, source = 'a'*64, 'b'*40
        structural = dict(structural_gate_passed=True, baseline=False, apk_sha256=sha, signer_sha256=CERT, package=PACKAGE, debuggable=False, version_code=300, version_policy_passed=True, pronunciation_assets=dict(archive_header_and_storage_gate_passed=True))
        devices = [dict(role=role, device_id=role, kind='physical', os='synthetic', apk_sha256=sha, installed_before_code=266, installed_after_code=300, in_place=True, uninstalled_or_cleared=False, migration={k:dict(before='c'*64, after='c'*64, checked=True) for k in DATA}, scenarios={k:dict(status='PASS', observed='synthetic fixture', evidence_sha256='d'*64) for k in SCENARIOS}) for role in ('phone','tablet')]
        report = dict(source=source, apk_sha256=sha, devices=devices, direct_deltas=[dict(base_code=i, base_sha256='e'*64, delta_sha256='f'*64, reconstructed_sha256=sha, status='PASS', evidence_sha256='d'*64) for i in range(262,267)])
        return report, structural, source, sha
    def test_complete(self):
        result = verify(*self.fixture()); self.assertTrue(result['evidence_fields_consistent']); self.assertFalse(result['release_approved'])
    def test_reject(self):
        cases = [lambda r,s:r.update(source='0'*40), lambda r,s:s.update(signer_sha256='0'*64), lambda r,s:s.update(baseline=True), lambda r,s:r['devices'].pop(), lambda r,s:r['devices'][1].update(device_id='phone'), lambda r,s:r['devices'][0].update(kind='emulator'), lambda r,s:r['devices'][0].update(installed_before_code=300), lambda r,s:r['devices'][0].update(uninstalled_or_cleared=True), lambda r,s:r['devices'][0]['migration']['words'].update(after='0'*64), lambda r,s:r['devices'][0]['scenarios']['offline'].update(status='NOT_RUN'), lambda r,s:r['devices'][0]['scenarios'].pop('replay'), lambda r,s:r['direct_deltas'].pop(), lambda r,s:r['direct_deltas'][0].update(reconstructed_sha256='0'*64), lambda r,s:r['direct_deltas'][1].update(base_code=262)]
        for i, mutate in enumerate(cases):
            with self.subTest(case=i):
                r,s,source,sha=self.fixture(); mutate(r,s)
                with self.assertRaises(ValueError): verify(r,s,source,sha)
        print('REJECTED_FIXTURES=14')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--selftest',action='store_true'); p.add_argument('--report',type=Path); p.add_argument('--structural',type=Path); p.add_argument('--source'); p.add_argument('--apk',type=Path); a=p.parse_args()
    if a.selftest:
        if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful(): raise SystemExit(1)
    else:
        if not all((a.report,a.structural,a.source,a.apk)): p.error('report, structural gate, pinned source and actual APK required')
        with a.apk.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
        print(json.dumps(verify(json.loads(a.report.read_text()),json.loads(a.structural.read_text()),a.source,sha),indent=2))
