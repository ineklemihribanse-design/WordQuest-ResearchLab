"""TrainingLab: manifest-bound reusable local adapter weights, no pickle.
Artifacts are research-only. GitHub retention is finite, not permanent storage.
Identity includes source model revision, corpus digest and architecture."""
import hashlib,json,os,pathlib,tempfile,unittest,re
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def corpus_digest(rows):
    raw=json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest()
def save(root,tensors,identity):
    from safetensors.torch import save_file
    root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
    assert tensors and all(k.endswith(('.a.weight','.b.weight')) for k in tensors)
    assert set(identity)=={'model','revision','corpus_sha256','epoch','rank','scale'}
    assert re.fullmatch(r'[a-f0-9]{40}',identity['revision']) and re.fullmatch(r'[a-f0-9]{64}',identity['corpus_sha256'])
    final=root/'adapter.safetensors';tmp=root/'adapter.tmp'
    save_file({k:v.detach().cpu().contiguous().clone() for k,v in tensors.items()},str(tmp))
    m=dict(schema=1,identity=identity,bytes=tmp.stat().st_size,sha256=digest(tmp),research_only=True)
    assert m['bytes']<=32*1024**2
    mt=root/'manifest.tmp';mt.write_text(json.dumps(m,sort_keys=True))
    os.replace(tmp,final);os.replace(mt,root/'manifest.json')
    return m
def load(root,identity,expected):
    from safetensors.torch import load_file
    root=pathlib.Path(root);p=root/'adapter.safetensors';m=root/'manifest.json'
    if m.stat().st_size>16384 or p.stat().st_size>32*1024**2:raise ValueError('size')
    d=json.loads(m.read_text())
    if d.get('schema')!=1 or d.get('identity')!=identity or d.get('research_only') is not True or d.get('bytes')!=p.stat().st_size or d.get('sha256')!=digest(p):raise ValueError('checkpoint mismatch')
    v=load_file(str(p))
    if set(v)!=set(expected) or any(v[k].shape!=expected[k].shape or v[k].dtype!=expected[k].dtype for k in v):raise ValueError('tensor mismatch')
    import torch
    if not all(torch.isfinite(t).all() for t in v.values()):raise ValueError('nonfinite')
    return v
class Tests(unittest.TestCase):
    def test_roundtrip_and_reject(self):
        import torch
        with tempfile.TemporaryDirectory() as w:
            t={'layer.a.weight':torch.ones(2,3),'layer.b.weight':torch.zeros(3,2)}
            i=dict(model='test',revision='a'*40,corpus_sha256='b'*64,epoch=1,rank=2,scale=2)
            save(w,t,i);z=load(w,i,t)
            self.assertTrue(all(torch.equal(z[k],t[k]) for k in t))
            with self.assertRaises(ValueError):load(w,dict(i,epoch=2),t)
            with self.assertRaises(ValueError):load(w,i,{'layer.a.weight':torch.ones(1)})
            p=pathlib.Path(w)/'adapter.safetensors';v=p.read_bytes();p.write_bytes(v[:-1]+bytes([v[-1]^1]))
            with self.assertRaises(ValueError):load(w,i,t)
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='traininglab_checkpoint_v1',passed=t.wasSuccessful(),tests=t.testsRun,release_eligible=False,scope='adapter weights only, not optimizer or exact training resume')),flush=True)
    raise SystemExit(not t.wasSuccessful())
