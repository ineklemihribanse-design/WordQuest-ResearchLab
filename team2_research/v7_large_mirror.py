"""Append selected verified Smart Turn training shards to owner private HF.
No public raw files, no test copies. Append-only with per-file manifest.
"""
import os,pathlib,tempfile,json,contextlib,logging,hashlib
import numpy as np
from huggingface_hub import HfApi,CommitOperationAdd
from v7_large_training import shard_list,REV
from v7_source_intake import SOURCE,TARGET,PREFIX,checked,digest
def run(work,report):
    token=os.environ.pop('HF_TOKEN','').strip()
    if not token:raise ValueError('missing token')
    pub=HfApi(token=False);dst=HfApi(token=token);m,shards=shard_list(pub)
    fs={s.rfilename:s for s in m.siblings}
    card=checked(SOURCE,REV,fs['README.md'],work)
    lic=checked(SOURCE,REV,fs['LICENSE'],work)
    assert 'Creative Commons Attribution 4.0 International' in card.read_text() and 'Attribution 4.0 International' in lic.read_text()
    root=PREFIX+'/smart-turn-v31/'+REV
    for i in np.linspace(0,len(shards)-1,6,dtype=int):
        s=shards[i];info=dst.dataset_info(TARGET,files_metadata=True);assert info.private
        existing={a.rfilename:a for a in info.siblings};name=root+'/'+s.rfilename
        if name in existing:
            assert existing[name].lfs and existing[name].lfs.sha256==s.lfs.sha256
            report.append(dict(status='already_verified',bytes=s.size,shard=s.rfilename));continue
        p=checked(SOURCE,REV,s,work)
        manifest=dict(source=SOURCE,revision=REV,source_file=s.rfilename,sha256=digest(p),bytes=s.size,license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',attribution='Pipecat team, Liva AI, Midcentury, MundoAI; Smart Turn v3.1 training dataset',modified=False,scope='original train shard; no test or speaker identification')
        body=json.dumps(manifest,sort_keys=True,indent=2).encode()
        content={name:p,name+'.provenance.json':body}
        for k,v in [(root+'/README.md',card),(root+'/LICENSE',lic)]:
            if k not in existing:content[k]=v
        ops=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=v if isinstance(v,bytes) else str(v)) for k,v in content.items()]
        dst.create_commit(repo_id=TARGET,repo_type='dataset',operations=ops,commit_message='Append verified Smart Turn training shard with CC BY attribution',parent_commit=info.sha)
        after=dst.dataset_info(TARGET,files_metadata=True);assert after.private
        remote={a.rfilename:a for a in after.siblings}
        assert remote[name].lfs.sha256==s.lfs.sha256 and name+'.provenance.json' in remote
        report.append(dict(status='VERIFIED',bytes=s.size,shard=s.rfilename))
        b=p.resolve();p.unlink(missing_ok=True)
        if b!=p:b.unlink(missing_ok=True)
if __name__=='__main__':
    report=[];logging.disable(logging.CRITICAL);failed=False
    try:
        with tempfile.TemporaryDirectory() as w,open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):run(w,report)
    except Exception as e:report.append(dict(status='FAILED_REDACTED',error_type=type(e).__name__));failed=True
    print(json.dumps(dict(sources=report,total_verified_bytes=sum(x.get('bytes',0) for x in report))),flush=True)
    raise SystemExit(int(failed))
