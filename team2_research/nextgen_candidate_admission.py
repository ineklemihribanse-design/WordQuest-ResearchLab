"""Candidate admission gate. Public metadata and verified config/card only.
No gated access, remote model code execution, distribution, GPU billing or APK.
"""
import argparse,hashlib,json,pathlib,re,tempfile
from huggingface_hub import HfApi,hf_hub_download
CATALOG={
 'omni_audio':'LiquidAI/LFM3-Audio-2B-GGUF',
 'omni_vision':'LiquidAI/LFM3-Omni-2B-GGUF',
 'cohere_nano':'CohereLabs/cohere-transcribe-2.0-nano',
 'parakeet_unified':'nvidia/parakeet-unified-en-0.6b',
 'olmicro275':'allenai/olmicro-275m-base',
 'olmicro450':'allenai/olmicro-450m-base',
 'olmicro810':'allenai/olmicro-810m-base',
 'olmicro1400':'allenai/olmicro-1.4b-base',
 'olmicro2700':'allenai/olmicro-2.7b-base',
 'lfm230':'LiquidAI/LFM2.5-230M',
 'gemma270':'google/gemma-3-270m-it',
 'granite350':'ibm-granite/granite-4.0-h-350m',
 'judge600':'LiquidAI/d1-omni-600M',
 'judge2000':'LiquidAI/d1-2B',
 'judge_omni':'LiquidAI/d1-Omni-2B',
 'nemotron':'nvidia/NVIDIA-NemotronLabs-VoiceChat-11B',
}
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def license_id(meta):
    return str(getattr(meta.card_data,'license',None) or '').lower()
def model_meta(repo):
    api=HfApi(token=False);m=api.model_info(repo,files_metadata=True)
    assert re.fullmatch(r'[0-9a-f]{40}',m.sha)
    return api.model_info(repo,revision=m.sha,files_metadata=True)
def verified(repo,m,name,work,cap=4*1024**3):
    s=next(x for x in m.siblings if x.rfilename==name)
    assert isinstance(s.size,int) and 0<s.size<=cap,(name,s.size)
    p=pathlib.Path(hf_hub_download(repo,name,revision=m.sha,token=False,cache_dir=work))
    assert p.stat().st_size==s.size
    if s.lfs:assert digest(p)==s.lfs.sha256
    else:
        b=p.read_bytes();assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==s.blob_id
    return p
def prepare_native(repo,work,cap=5*1024**3):
    m=model_meta(repo)
    assert not m.private and not m.gated and license_id(m)=='apache-2.0'
    names=[v.rfilename for v in m.siblings if '/' not in v.rfilename and (v.rfilename.endswith(('.json','.safetensors','.model','.txt','.jinja','.tiktoken')))]
    assert 'config.json' in names and any(n.endswith('.safetensors') for n in names)
    config=verified(repo,m,'config.json',work,1024**2)
    cfg=json.loads(config.read_text())
    assert not cfg.get('auto_map'),'remote code disallowed in automatic native inference'
    total=sum(x.size for x in m.siblings if x.rfilename in names)
    assert total<=cap,'model cap'
    for n in names:verified(repo,m,n,work,cap)
    emit(event='native_model_verified',repo=repo,revision=m.sha,license=license_id(m),bytes=total,config_sha256=digest(config))
    return config.parent,m
def audit(key):
    repo=CATALOG[key];m=model_meta(repo);lic=license_id(m)
    fs={s.rfilename:s for s in m.siblings};license_name=str(getattr(m.card_data,'license_name',None) or '')
    weights=[s for s in m.siblings if s.rfilename.endswith(('.safetensors','.gguf','.nemo'))]
    result=dict(candidate=key,repo=repo,revision=m.sha,license=lic,license_name=license_name,gated=bool(m.gated),private=bool(m.private),weight_file_count=len(weights),all_weight_variant_bytes=sum(s.size or 0 for s in weights),native_config=False,remote_code_required=None,release_eligible=False)
    if not m.gated and not m.private:
        with tempfile.TemporaryDirectory() as w:
            for n in ('README.md','LICENSE','LICENSE.txt','config.json'):
                if n not in fs or not isinstance(fs[n].size,int) or fs[n].size>2*1024**2:continue
                p=verified(repo,m,n,w,2*1024**2);result[n+'_sha256']=digest(p)
                if n=='config.json':
                    c=json.loads(p.read_text());result.update(native_config=True,model_type=c.get('model_type'),remote_code_required=bool(c.get('auto_map')))
    result['admission']='metadata_verified_only' if lic and not m.gated and not m.private else 'blocked_access_or_license'
    emit(experiment='nextgen_candidate_audit',**result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',choices=CATALOG,required=True);a=p.parse_args();audit(a.key)
