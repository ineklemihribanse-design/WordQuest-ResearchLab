"""Transactional model-pack activation prototype for Linux research tests.
App-private directory assumption, single engine lock, verified staged copy.
No network, production key, native graph execution, or Android deployment.
"""
import fcntl,hashlib,json,os,pathlib,shutil,tempfile,zipfile
from model_pack_contract import verify,require,MAX_PACK,ENGINES,HEX
from active_pack_integrity import verify_payload

def syncdir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def state(root):
    p=root/'active.json'
    if not p.exists():return None
    obj=json.loads(p.read_text())
    require(isinstance(obj,dict) and set(obj)=={'version','manifest_sha256'},'bad active state')
    require(type(obj['version']) is int and obj['version']>=1 and isinstance(obj['manifest_sha256'],str) and HEX.fullmatch(obj['manifest_sha256']),'bad active state')
    require((root/('pack-'+obj['manifest_sha256'])).is_dir(),'active pack missing')
    return obj

def activate(archive,store,policy,smoke_test):
    """Trusted local policy and callback; publish pointer only after validation.
    Existing generations are retained; callers must serialize readers and future GC.
    A power failure may leave an unreferenced generation, never an early activation.
    """
    engine=policy['engine'];require(engine in ENGINES,'unknown engine')
    root=pathlib.Path(store)/engine;root.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (root/'install.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old=state(root)
        args=dict(policy)
        if old:args['min_version']=max(args['min_version'],old['version'])
        with tempfile.TemporaryDirectory(prefix='.stage-',dir=root) as d:
            stage=pathlib.Path(d);local=stage/'candidate.zip'
            size=0
            with open(archive,'rb') as src,local.open('xb') as out:
                for b in iter(lambda:src.read(1024**2),b''):
                    size+=len(b);require(size<=MAX_PACK,'archive exceeds budget');out.write(b)
                out.flush();os.fsync(out.fileno())
            m=verify(local,**args)
            digest=args['expected_manifest_sha']
            if old and m['version']==old['version']:
                require(old['manifest_sha256']==digest,'version reuse')
                verify_payload(root/('pack-'+digest),m['files'])
                return dict(old,status='already_active')
            payload=stage/'payload';payload.mkdir()
            with zipfile.ZipFile(local) as z:
                for name,info in m['files'].items():
                    p=payload/name;p.parent.mkdir(parents=True,exist_ok=True)
                    h=hashlib.sha256();n=0
                    with z.open(name) as src,p.open('xb') as out:
                        for b in iter(lambda:src.read(1024**2),b''):
                            n+=len(b);require(n<=info['bytes'],'size changed');h.update(b);out.write(b)
                        out.flush();os.fsync(out.fileno())
                    require(n==info['bytes'] and h.hexdigest()==info['sha256'],'staged hash mismatch')
            require(smoke_test(payload,m) is True,'engine smoke test failed')
            for name,info in m['files'].items():
                p=payload/name
                with p.open('rb') as f:require(p.stat().st_size==info['bytes'] and hashlib.file_digest(f,'sha256').hexdigest()==info['sha256'],'smoke test modified payload')
            require({str(p.relative_to(payload)) for p in payload.rglob('*') if p.is_file()}==set(m['files']),'smoke test changed inventory')
            for p in sorted((p for p in payload.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):syncdir(p)
            syncdir(payload)
            dest=root/('pack-'+digest)
            # Never overwrite a generation that might be in use. A prior interrupted
            # install of this version must be resolved explicitly.
            require(not dest.exists(),'orphan generation needs review')
            os.rename(payload,dest);syncdir(root)
            new=dict(version=m['version'],manifest_sha256=digest)
            pointer=stage/'active.json'
            with pointer.open('x') as f:
                json.dump(new,f,sort_keys=True);f.flush();os.fsync(f.fileno())
            os.replace(pointer,root/'active.json');syncdir(root)
            return dict(new,status='activated')
