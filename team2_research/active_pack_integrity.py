"""Read-only active model pack verification; research, not release approval."""
import hashlib
import os
import stat
from pathlib import Path


def verify_payload(root, files):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('invalid payload root')
    actual = set()
    expected_dirs = {str(p) for name in files for p in Path(name).parents if str(p) != '.'}
    for base, dirs, names in os.walk(root, followlinks=False):
        for name in dirs:
            p = Path(base) / name
            if p.is_symlink() or str(p.relative_to(root)) not in expected_dirs:
                raise ValueError('unexpected payload directory')
        for name in names:
            p = Path(base) / name
            relative = str(p.relative_to(root))
            if relative not in files or not stat.S_ISREG(p.lstat().st_mode):
                raise ValueError('unexpected payload entry')
            info = files[relative]
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, 'rb') as f:
                s = os.fstat(f.fileno())
                if not stat.S_ISREG(s.st_mode) or s.st_size != info['bytes']:
                    raise ValueError('payload size mismatch')
                if hashlib.file_digest(f, 'sha256').hexdigest() != info['sha256']:
                    raise ValueError('payload hash mismatch')
            actual.add(relative)
    if actual != set(files):
        raise ValueError('payload inventory mismatch')
    return True
