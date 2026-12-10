"""Append a gate-passed GrammarLab research export to owner private HF only."""
import contextlib,hashlib,json,logging,os,pathlib,re
from huggingface_hub import HfApi,CommitOperationAdd
from v7_source_intake import TARGET,digest
def run():
    p=pathlib.Path(os.environ['WQ_UPLOAD_DIR'])
    m=json.loads((p/'manifest.json').read_text())
    assert m['release_eligible'] is False and m['sentence']['passed']
    assert m['schema']==2 and m['kind'] in ('checkpoint','mobile_candidate')
    assert m['exports']['fp32']['max_probability_error']<.002
    if m['kind']=='checkpoint':
        assert 'trainable_delta.safetensors' in m['files'] and not any(n.endswith('.onnx') for n in m['files'])
    else:
        q=m['exports']['mixed'];b=m['sentence']['dev'];d=q['dev']
        assert q['quality_gate_pass'] and d['precision']>=.95 and d['recall']>=.5 and d['precision']>=b['precision']-.02 and d['recall']>=b['recall']-.03
        assert 'sentence_mixed_int8.onnx' in m['files']
    assert set(x.name for x in p.iterdir())==set(m['files'])|{'manifest.json'}
    assert sum(x.stat().st_size for x in p.iterdir())<=600*1024**2
    for name,info in m['files'].items():
        assert re.fullmatch('[A-Za-z0-9._-]+',name) and name not in ('.','..')
        f=p/name;assert f.is_file() and not f.is_symlink() and f.stat().st_size==info['bytes'] and digest(f)==info['sha256']
    token=os.environ.pop('HF_TOKEN','').strip();assert token
    api=HfApi(token=token);info=api.dataset_info(TARGET,files_metadata=True);assert info.private
    runid=os.environ['GITHUB_RUN_ID'];attempt=os.environ['GITHUB_RUN_ATTEMPT'];assert runid.isdigit() and attempt.isdigit()
    prefix='team2_public_sources/v7/grammar-research/'+runid+'-'+attempt+'/'+m['kind']
    files={prefix+'/'+f.name:f for f in p.iterdir()}
    existing={s.rfilename:s for s in info.siblings}
    def match(s,f):
        if s.size!=f.stat().st_size:return False
        if s.lfs:return s.lfs.sha256==digest(f)
        b=f.read_bytes()
        return s.blob_id==hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
    for n,f in files.items():
        if n in existing:assert match(existing[n],f),'existing package mismatch'
    ops=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(f)) for n,f in files.items() if n not in existing]
    if ops:api.create_commit(repo_id=TARGET,repo_type='dataset',operations=ops,commit_message='Append gated V7 grammar sentence research model, provenance and quantization metrics',parent_commit=info.sha)
    after=api.dataset_info(TARGET,files_metadata=True);assert after.private
    remote={s.rfilename:s for s in after.siblings}
    assert all(n in remote and match(remote[n],f) for n,f in files.items())
    return dict(status='VERIFIED_PRIVATE_RESEARCH_EXPORT',kind=m['kind'],files=len(files),bytes=sum(f.stat().st_size for f in files.values()),revision=after.sha,release_eligible=False)
if __name__=='__main__':
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):r=run()
    except Exception as e:
        print(json.dumps(dict(status='FAILED_REDACTED',error_type=type(e).__name__)),flush=True);raise SystemExit(1)
    print(json.dumps(r),flush=True)
