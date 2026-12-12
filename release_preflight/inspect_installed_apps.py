"""Read-only device inventory. Requires USB debugging and Android SDK locally.
No install/uninstall, no app data access, no signing credentials, no uploads.
Pulls installed base APKs into a new local private evidence directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

BASE_PACKAGE = 'com.kelimebulmacasi.a1.practice'
KNOWN_PACKAGE = BASE_PACKAGE + '.fresh'
KNOWN_CERT = '29f9449cef86e511bb8256ca1db58580ff88dd1badd034ff79b81c6df662bce6'
KNOWN_CODE = 266


def run(args):
    p = subprocess.run([str(x) for x in args], capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=300)
    if p.returncode:
        raise RuntimeError('Command failed: ' + Path(str(args[0])).name + ' (exit ' + str(p.returncode) + ')')
    return p.stdout


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inspect(adb, aapt, jar, java, serial, role, package, root):
    def device(*args):
        return run([adb, '-s', serial, *args])
    if device('get-state').strip() != 'device':
        raise RuntimeError(role + ': device not ready')
    paths = [s.removeprefix('package:').strip() for s in device('shell', 'pm', 'path', package).splitlines() if s.startswith('package:')]
    bases = [p for p in paths if p.endswith('/base.apk')]
    if len(bases) != 1:
        raise RuntimeError(role + ': expected exactly one installed base APK for requested package')
    # Pass each path as a separate process argument; no shell string or arbitrary command.
    dest = root / (role + '-installed-base.apk')
    device('pull', bases[0], dest)
    badging = run([aapt, 'dump', 'badging', dest])
    header = [l for l in badging.splitlines() if l.startswith('package: ')]
    if len(header) != 1:
        raise ValueError(role + ': missing package header')
    fields = dict(re.findall(r"([A-Za-z]+)='([^']*)'", header[0]))
    if fields.get('name') != package or not fields.get('versionCode', '').isdigit():
        raise ValueError(role + ': installed APK identity mismatch')
    code = int(fields['versionCode'])
    if code <= 0 or not fields.get('versionName'):
        raise ValueError(role + ': invalid installed version')
    verified = run([java, '-jar', jar, 'verify', '--verbose', '--print-certs', dest])
    certs = re.findall(r'^Signer #\d+ certificate SHA-256 digest:\s*([0-9a-fA-F]{64})\s*$', verified, re.M)
    if len(certs) != 1:
        raise ValueError(role + ': expected exactly one verified signer; manual review required')
    cert = certs[0].lower()
    return dict(role=role, package=package, version_code=code,
                version_name=fields['versionName'], signer_sha256=cert,
                apk_sha256=sha(dest), apk_bytes=dest.stat().st_size,
                split_count=len(paths)-1, base_file=dest.name,
                known_fresh_signer=(package == KNOWN_PACKAGE and cert == KNOWN_CERT),
                os=device('shell', 'getprop', 'ro.build.version.release').strip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sdk', type=Path, default=os.getenv('ANDROID_HOME') or os.getenv('ANDROID_SDK_ROOT'))
    p.add_argument('--phone', required=True, help='ADB serial of physical phone')
    p.add_argument('--tablet', required=True, help='ADB serial of physical tablet')
    p.add_argument('--phone-package', choices=[BASE_PACKAGE, KNOWN_PACKAGE], default=KNOWN_PACKAGE)
    p.add_argument('--tablet-package', choices=[BASE_PACKAGE, KNOWN_PACKAGE], default=KNOWN_PACKAGE)
    p.add_argument('--output', type=Path, required=True, help='New local evidence directory')
    p.add_argument('--java', default='java')
    a = p.parse_args()
    if not a.sdk or a.phone == a.tablet:
        p.error('Android SDK and two distinct device serials are required')
    sdk = a.sdk.resolve(strict=True)
    exe = '.exe' if os.name == 'nt' else ''
    adb = sdk / 'platform-tools' / ('adb' + exe)
    tools = sdk / 'build-tools' / '35.0.0'
    aapt = tools / ('aapt' + exe)
    jar = tools / 'lib' / 'apksigner.jar'
    for file in (adb, aapt, jar):
        if not file.is_file():
            p.error('Missing SDK component: ' + str(file))
    root = a.output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        phone = inspect(adb,aapt,jar,a.java,a.phone,'phone',a.phone_package,root)
        tablet = inspect(adb,aapt,jar,a.java,a.tablet,'tablet',a.tablet_package,root)
        same = phone['package'] == tablet['package'] and phone['signer_sha256'] == tablet['signer_sha256']
        known = same and phone['known_fresh_signer'] and tablet['known_fresh_signer']
        report = dict(devices=[phone,tablet], same_package_and_signer=same,
                      known_public_fresh_signer=known,
                      minimum_candidate_version_code=max(KNOWN_CODE,phone['version_code'],tablet['version_code'])+1 if same else None,
                      split_install_requires_review=any(d['split_count'] for d in (phone,tablet)),
                      package_identity_review_required=not known,
                      device_upgrade_verified=False,release_approved=False)
        (root/'installed-identity.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report,indent=2))
    except Exception as e:
        # Do not report any failed or partial collection as a successful inventory.
        (root/'INCOMPLETE.txt').write_text(type(e).__name__+'\n',encoding='utf-8')
        raise

if __name__ == '__main__':
    main()
