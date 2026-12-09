"""Append only verified public source files to owner private HF. No secret or private logs."""
import os,pathlib,tempfile,hashlib,json,contextlib,logging
from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd
TARGET='ineklemihribanse-design/SpeechLab-Data'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main(work,report):
    token=os.environ.pop('HF_TOKEN','')
    assert token
    pub=HfApi(token=False);dst=HfApi(token=token)
    for repo,slug,author,limit in [
        ('PolyAI/banking77','banking77','PolyAI / Casanueva et al. (2020)',8*1024**2),
        ('TheAgenticDataCompany/open-yap-1k','open-yap-sample','The Agentic Data Company (2026)',1024**3)]:
        m=pub.dataset_info(repo,files_metadata=True);lic=getattr(m.card_data,'license',None)
        assert lic in ('cc-by-4.0',['cc-by-4.0']) and not m.gated
        if slug=='banking77':
            candidates=[s for s in m.siblings if '/train-' in s.rfilename and s.rfilename.endswith('.parquet')]
        else:
            candidates=[s for s in m.siblings if s.rfilename.startswith('shard-') and s.rfilename.endswith('.tar')]
            lp=pathlib.Path(hf_hub_download(repo,'LICENSE.txt',repo_type='dataset',revision=m.sha,token=False,cache_dir=work))
            license_text=lp.read_text()
            assert 'CC-BY-4.0' in license_text and 'sample dataset' in license_text and 'do not attempt to identify' in license_text
        candidates=[s for s in candidates if s.lfs and isinstance(s.size,int) and 0<s.size<=limit]
        if not candidates:
            report.append(dict(source=slug,status='BLOCKED_NO_BOUNDED_FILE'));continue
        item=min(candidates,key=lambda s:s.size)
        p=pathlib.Path(hf_hub_download(repo,item.rfilename,repo_type='dataset',revision=m.sha,token=False,cache_dir=work))
        assert p.stat().st_size==item.size and sha(p)==item.lfs.sha256
        info=dst.dataset_info(TARGET,files_metadata=True);assert info.private
        name='team2_public_sources/v3/'+slug+'/'+m.sha+'/'+pathlib.PurePosixPath(item.rfilename).name
        prior={s.rfilename:s for s in info.siblings}
        if name not in prior:
            record=dict(source=repo,revision=m.sha,source_path=item.rfilename,sha256=item.lfs.sha256,bytes=item.size,license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',attribution=author,modified=False,scope='public sample/train only; no sealed test; no speaker identification or voice cloning')
            ops=[CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(p)),CommitOperationAdd(path_in_repo=name+'.provenance.json',path_or_fileobj=json.dumps(record,indent=2).encode())]
            if slug=='open-yap-sample':ops.append(CommitOperationAdd(path_in_repo=name+'.LICENSE.txt',path_or_fileobj=str(lp)))
            dst.create_commit(repo_id=TARGET,repo_type='dataset',operations=ops,commit_message='Append verified public source with attribution',parent_commit=info.sha)
        after=dst.dataset_info(TARGET,files_metadata=True)
        match=next(s for s in after.siblings if s.rfilename==name)
        assert match.lfs and match.lfs.sha256==item.lfs.sha256
        report.append(dict(source=slug,status='VERIFIED',bytes=item.size,revision=m.sha))
        p.unlink(missing_ok=True)
if __name__=='__main__':
    logging.disable(logging.CRITICAL);r=[]
    try:
        with tempfile.TemporaryDirectory() as w,open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):main(w,r)
    except Exception as e:
        print(json.dumps(dict(status='FAILED_REDACTED',error_type=type(e).__name__,sources=r)),flush=True);raise SystemExit(1)
    print(json.dumps(dict(status='COMPLETE' if all(x['status']=='VERIFIED' for x in r) else 'PARTIAL',sources=r)),flush=True)
