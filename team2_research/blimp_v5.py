"""BLiMP: public benchmark-only mirror and bounded frozen model pair ranking.
No BLiMP training, no sealed gold claim. License CC BY 4.0, Warstadt et al.
"""
import argparse,pathlib,hashlib,json,os,contextlib,logging,collections,time
import numpy as np
from huggingface_hub import HfApi,CommitOperationAdd
from streaming_zipformer_queue import verify_file
from voice_real_pilot import out,license_is,digest
from reliability_v5 import upper,select_threshold,audit
SOURCE='nyu-mll/blimp';TARGET='ineklemihribanse-design/SpeechLab-Data'
def assets(work):
    api=HfApi(token=False);m=api.dataset_info(SOURCE,files_metadata=True)
    assert license_is(m.card_data.license,'cc-by-4.0') and not m.gated
    names=[s for s in m.siblings if s.rfilename.endswith('.parquet')]
    assert len(names)==67 and all(s.size and 0<s.size<1024**2 for s in names)
    assert sum(s.size for s in names)<16*1024**2
    return api,m,names
def mirror(work):
    token=os.environ.pop('HF_TOKEN','');assert token
    api,m,names=assets(work);dst=HfApi(token=token);info=dst.dataset_info(TARGET,files_metadata=True);assert info.private
    prior={x.rfilename:x for x in info.siblings};ops=[];expected={};total=0
    prefix='team2_public_sources/v5/blimp_evaluation_only/'+m.sha+'/'
    for x in names:
        p=verify_file(api,SOURCE,m,x.rfilename,work,'dataset');assert p.stat().st_size==x.size
        sha=digest(p);total+=x.size;name=prefix+x.rfilename;expected[name]=dict(sha256=sha,git_blob=hashlib.sha1(('blob '+str(p.stat().st_size)+'\0').encode()+p.read_bytes()).hexdigest())
        if name not in prior:ops.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(p)))
        else:assert (prior[name].lfs.sha256==sha if prior[name].lfs else prior[name].blob_id==expected[name]['git_blob'])
    provenance=dict(source=SOURCE,revision=m.sha,license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',attribution='Warstadt et al., BLiMP (2020), https://github.com/alexwarstadt/blimp',scope='EVALUATION ONLY, not fit or final sealed student gold',files=expected)
    manifest=prefix+'PROVENANCE.json'
    if manifest not in prior:ops.append(CommitOperationAdd(path_in_repo=manifest,path_or_fileobj=json.dumps(provenance,indent=2).encode()))
    if ops:dst.create_commit(repo_id=TARGET,repo_type='dataset',operations=ops,parent_commit=info.sha,commit_message='Append BLiMP evaluation-only benchmark with source attribution')
    after=dst.dataset_info(TARGET,files_metadata=True);actual={s.rfilename:s for s in after.siblings}
    assert manifest in actual
    assert all(n in actual and (actual[n].lfs.sha256==hashes['sha256'] if actual[n].lfs else actual[n].blob_id==hashes['git_blob']) for n,hashes in expected.items())
    return dict(status='VERIFIED',source=SOURCE,revision=m.sha,files=len(expected),bytes=total,scope='benchmark only')
def bench(work,cap):
    import torch,pyarrow.parquet as pq
    from transformers import AutoTokenizer,AutoModelForMaskedLM
    api,m,names=assets(work);torch.set_num_threads(1);meta=api.model_info('distilbert/distilroberta-base',files_metadata=True)
    assert license_is(meta.card_data.license,'apache-2.0')
    avail={s.rfilename for s in meta.siblings};files=[n for n in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt') if n in avail]
    assert 'model.safetensors' in files and 'config.json' in files
    f={n:verify_file(api,'distilbert/distilroberta-base',meta,n,work,'model') for n in files}
    base=f['config.json'].parent;tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False);model=AutoModelForMaskedLM.from_pretrained(base,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    def pll(text):
        ids=tok(text,return_tensors='pt',truncation=False).input_ids[0]
        idx=[i for i,v in enumerate(ids.tolist()) if v not in tok.all_special_ids]
        assert 0<len(idx)<=96
        scores=[]
        with torch.inference_mode():
            for start in range(0,len(idx),16):
                pos=torch.tensor(idx[start:start+16]);batch=ids.repeat(len(pos),1);ar=torch.arange(len(pos));batch[ar,pos]=tok.mask_token_id
                logits=model(batch).logits[ar,pos,:].log_softmax(-1)
                scores.extend(logits[ar,ids[pos]].tolist())
        return float(np.mean(scores))
    data={'cal':[],'dev':[]};seen=set();total_rows=0
    for x in sorted(names,key=lambda z:z.rfilename):
        p=verify_file(api,SOURCE,m,x.rfilename,work,'dataset');rows=pq.read_table(p).to_pylist();total_rows+=len(rows)
        family=x.rfilename.split('/')[0]
        # Whole phenomenon disjoint between cal and dev. Pair ranking, not a
        # standalone grammar correction classifier; no test-based training.
        split='cal' if int(hashlib.sha256(family.encode()).hexdigest()[:8],16)%4==0 else 'dev'
        indices=np.random.default_rng(762).permutation(len(rows))[:cap];wins=ties=0;count=0
        for i in indices:
            r=rows[int(i)];good=r['sentence_good'];bad=r['sentence_bad']
            key=hashlib.sha256((good+'\0'+bad).encode()).hexdigest()
            if key in seen:continue
            seen.add(key);margin=pll(good)-pll(bad);correct=int(margin>0)
            # Confidence is absolute score gap, NOT calibrated probability.
            data[split].append((correct,abs(margin),family));wins+=correct;ties+=margin==0;count+=1
        out(dict(experiment='blimp_pair_ranking',family=family,split=split,pairs=count,correct=wins,ties=int(ties),accuracy=wins/count if count else None))
    assert total_rows==67000 and all(data.values())
    def pack(rows):return np.array([1]*len(rows)),np.array([r[0] for r in rows]),np.array([r[1] for r in rows]),np.array([r[2] for r in rows])
    y,p,c,g=pack(data['cal']);dy,dp,dc,dg=pack(data['dev'])
    sel=select_threshold(y,p,c,[0,.05,.1,.2,.4,.8],risk=.02,groups=g,min_accepted=10)
    result=audit(dy,dp,dc,sel['threshold'],groups=dg,risk=.02,min_coverage=.8)
    out(dict(experiment='blimp_reliability',source_revision=m.sha,model_revision=meta.sha,full_source_pairs=total_rows,scored_pairs=len(y)+len(dy),cal_accuracy=float(p.mean()),dev_accuracy=float(dp.mean()),cal_families=len(set(g)),dev_families=len(set(dg)),selection=sel,independent_development_audit=result,scope='frozen MLM relative acceptability, not standalone correction; family-level any-error risk is conservative; public benchmark not sealed',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--track',choices=['mirror','bench'],required=True);p.add_argument('--cap',type=int,default=12);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.track=='mirror':
        logging.disable(logging.CRITICAL)
        try:
            with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):result=mirror(a.work)
        except Exception as e:
            print(json.dumps(dict(status='FAILED_REDACTED',error_type=type(e).__name__)));raise SystemExit(1)
        print(json.dumps(result))
    else:bench(a.work,a.cap)
