"""Research-only verified active model access; app-private Linux store.
The callback must finish all model use before returning; no Android acceptance.
"""
import fcntl
from pathlib import Path
from model_pack_contract import verify, require, ENGINES
from model_pack_activation import state
from active_pack_integrity import verify_payload


def with_verified_active(archive, store, policy, use):
    """Check trusted signed archive and installed bytes under the install lock.
    Missing/corrupt/stale packs raise; never execute the callback on rejection.
    Callers must handle failure safely and must not retain an open model handle.
    The lock coordinates cooperative writers, not a hostile filesystem.
    """
    engine = policy['engine']
    require(engine in ENGINES, 'unknown engine')
    root = Path(store) / engine
    require(root.is_dir() and not root.is_symlink(), 'engine unavailable')
    with (root / 'install.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = state(root)
        require(old is not None, 'no active model')
        require(old['manifest_sha256'] == policy['expected_manifest_sha'], 'active pin mismatch')
        m = verify(archive, **policy)
        require(m['version'] == old['version'], 'active version mismatch')
        payload = root / ('pack-' + old['manifest_sha256'])
        verify_payload(payload, m['files'])
        return use(payload, m)
