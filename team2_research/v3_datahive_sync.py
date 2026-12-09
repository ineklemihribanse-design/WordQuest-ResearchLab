"""Private append-only transfer of the expressly consented DataHive open sample.
No resale, voice cloning, identification or publication of personal data.
No source records or credentials in public logs. Full 100h requires separate access.
"""
import argparse,contextlib,hashlib,json,logging,os,pathlib,tempfile
SOURCE='datahiveai/en-us-conversations-sample'
TARGET='ineklemihribanse-design/SpeechLab-Data'
PREFIX='team2_public_sources/v3'
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def fetch(work):
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi(token=False);m=api.dataset_info(SOURCE,files_metadata=True)
    assert not m.private and not m.gated
    assert getattr(m.card_data,'license',None) in ('cc-by-4.0',['cc-by-4.0'])
    specs={s.rfilename:s for s in m.siblings}
    names=['README.md','preview/metadata.jsonl']+sorted(n for n in specs if n.startswith('preview/') and n.endswith('.ogg'))
    assert len(names)==38 and sum(specs[n].size for n in names)<=384*1024**2
    paths={}
    for name in names:
        p=pathlib.Path(hf_hub_download(SOURCE,name,repo_type='dataset',revision=m.sha,token=False,local_dir=work))
        spec=specs[name];assert p.stat().st_size==spec.size
        if spec.lfs:assert digest(p)==spec.lfs.sha256
        else:
            b=p.read_bytes();assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==spec.blob_id
        paths[name]=p
    card=paths['README.md'].read_text()
    assert 'AI model training' in card and 'explicitly consent' in card and 'CC BY 4.0' in card
    return m,paths
def sync(work,result):
    from huggingface_hub import HfApi,CommitOperationAdd
    token=os.environ.pop('HF_TOKEN','').strip();assert token
    m,paths=fetch(work)
    api=HfApi(token=token);info=api.dataset_info(TARGET,files_metadata=True);assert info.private
    root=PREFIX+'/datahive/'+m.sha
    existing={s.rfilename:s for s in info.siblings};ops=[]
    hashes={n:digest(p) for n,p in paths.items()}
    for n,p in paths.items():
        remote=root+'/'+n
        if remote in existing:
            x=existing[remote]
            if x.lfs:assert x.lfs.sha256==hashes[n]
            else:
                b=p.read_bytes();assert x.blob_id==hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
        else:ops.append(CommitOperationAdd(path_in_repo=remote,path_or_fileobj=str(p)))
    manifest=dict(source=SOURCE,revision=m.sha,license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',attribution='DataHive AI, North American English Conversations open sample',source_url='https://huggingface.co/datasets/'+SOURCE,modified=False,no_resale=True,internal_research_only=True,hashes=hashes,transcripts='automatic; not verbatim gold')
    mp=root+'/provenance.json';body=json.dumps(manifest,indent=2,sort_keys=True).encode()
    if mp not in existing:ops.append(CommitOperationAdd(path_in_repo=mp,path_or_fileobj=body))
    if ops:api.create_commit(repo_id=TARGET,repo_type='dataset',operations=ops,commit_message='Append consented CC BY DataHive open sample and provenance',parent_commit=info.sha,token=token)
    after=api.dataset_info(TARGET,files_metadata=True);assert after.private
    remote={s.rfilename:s for s in after.siblings}
    for n,p in paths.items():
        x=remote[root+'/'+n]
        if x.lfs:assert x.lfs.sha256==hashes[n]
        else:
            b=p.read_bytes();assert x.blob_id==hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
    assert mp in remote
    result.update(status='VERIFIED',files=len(paths),audio_files=36,bytes=sum(p.stat().st_size for p in paths.values()),source_revision=m.sha,license='CC BY 4.0')
if __name__=='__main__':
    logging.disable(logging.CRITICAL);result={}
    try:
        with tempfile.TemporaryDirectory() as w,open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):sync(pathlib.Path(w),result)
    except Exception as e:
        print(json.dumps(dict(status='FAILED_REDACTED',error_type=type(e).__name__)),flush=True);raise SystemExit(1)
    print(json.dumps(result),flush=True)
