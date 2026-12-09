"""Append-only source registry sync and bounded licensed AMI shard mirror.
HF credentials only in this job. No private content or remote paths in logs.
All upstream sources remain accessible by reference; no restricted corpus copied.
"""
import argparse,contextlib,hashlib,json,logging,os,pathlib,sys,tempfile
TARGET='ineklemihribanse-design/SpeechLab-Data'
PREFIX='team2_public_sources/v2'
CAP=512*1024*1024
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def run(registry,work,result):
    from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd
    public=HfApi(token=False)
    data=json.loads(registry.read_text())
    for s in data['sources']:
        if '/' not in s['id'] or s['id'] in ('mrpl2',):continue
        if not s['url'].startswith('https://huggingface.co/datasets/'):continue
        try:
            m=public.dataset_info(s['id'],files_metadata=True)
            s['revision']=m.sha;s['file_count']=len(m.siblings)
            s['declared_license']=getattr(m.card_data,'license',None)
        except Exception:s['metadata_status']='unavailable'
    token=os.environ.pop('HF_TOKEN','').strip()
    if not token:raise ValueError('missing token')
    dest=HfApi(token=token);info=dest.dataset_info(TARGET,files_metadata=True)
    if not info.private:raise ValueError('target must be private')
    existing={s.rfilename for s in info.siblings}
    body=json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True).encode()
    name=PREFIX+'/registry-'+hashlib.sha256(body).hexdigest()[:16]+'.json'
    if name not in existing:
        commit=dest.create_commit(repo_id=TARGET,repo_type='dataset',operations=[CommitOperationAdd(path_in_repo=name,path_or_fileobj=body)],commit_message='Append versioned WordQuest public-source catalog',parent_commit=info.sha,token=token)
        result['registry']='written';result['registry_sources']=len(data['sources'])
    else:result['registry']='already_exists';result['registry_sources']=len(data['sources'])
    # One original, unmodified train shard; no full duplication of public corpora.
    upstream='edinburghcstr/ami';m=public.dataset_info(upstream,files_metadata=True)
    lic=getattr(m.card_data,'license',None)
    if lic not in ('cc-by-4.0',['cc-by-4.0']):
        result['mirror']='blocked_license';return
    candidates=[s for s in m.siblings if s.rfilename.startswith('ihm/train-') and s.rfilename.endswith('.parquet') and s.lfs and isinstance(s.size,int) and 0<s.size<=CAP]
    if not candidates:result['mirror']='no_shard_within_512MiB_budget';return
    f=min(candidates,key=lambda s:s.size)
    path=PREFIX+'/ami/'+m.sha+'/'+pathlib.PurePosixPath(f.rfilename).name
    info=dest.dataset_info(TARGET,files_metadata=True)
    if not info.private:raise ValueError('target privacy changed')
    existing={s.rfilename:s for s in info.siblings}
    if path in existing:
        if not existing[path].lfs or existing[path].lfs.sha256!=f.lfs.sha256:raise ValueError('mirror collision')
        result['mirror']='already_exists';result['mirror_bytes']=f.size;return
    local=pathlib.Path(hf_hub_download(upstream,f.rfilename,repo_type='dataset',revision=m.sha,token=False,cache_dir=work))
    if local.stat().st_size!=f.size or sha256(local)!=f.lfs.sha256:raise ValueError('source hash mismatch')
    attribution=json.dumps(dict(source=upstream,source_path=f.rfilename,source_revision=m.sha,sha256=f.lfs.sha256,license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',attribution='AMI Consortium / University of Edinburgh, AMI Meeting Corpus',source_url='https://groups.inf.ed.ac.uk/ami/',modified=False,split='upstream train; development use only'),indent=2).encode()
    dest.create_commit(repo_id=TARGET,repo_type='dataset',operations=[CommitOperationAdd(path_in_repo=path,path_or_fileobj=str(local)),CommitOperationAdd(path_in_repo=path+'.provenance.json',path_or_fileobj=attribution)],commit_message='Append bounded CC BY AMI train shard with provenance',parent_commit=info.sha,token=token)
    after=dest.dataset_info(TARGET,files_metadata=True)
    match=next(s for s in after.siblings if s.rfilename==path)
    if not match.lfs or match.lfs.sha256!=f.lfs.sha256:raise ValueError('uploaded hash mismatch')
    result.update(mirror='verified',mirror_bytes=f.size)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registry',type=pathlib.Path,required=True);a=p.parse_args()
    logging.disable(logging.CRITICAL);r={}
    try:
        with tempfile.TemporaryDirectory() as w,open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            run(a.registry,w,r)
    except Exception as e:
        # Exception type only: never expose credentials, target metadata, names or HTTP bodies.
        r.update(status='FAILED_REDACTED',error_type=type(e).__name__)
        print(json.dumps(r),flush=True);raise SystemExit(1)
    print(json.dumps(dict(status='COMPLETE',**r)),flush=True)
