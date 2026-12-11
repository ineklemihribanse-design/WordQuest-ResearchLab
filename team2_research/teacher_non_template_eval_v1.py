"""Matched zero-adapter and restored teacher non-template diagnostics. No retraining."""
import argparse,hashlib,json,pathlib,re,tempfile,time,resource,os
import numpy as np
import torch
from torch import nn
from transformers_plugin import register
from transformers import AutoTokenizer,AutoModelForCausalLM
from nextgen_candidate_admission import CATALOG,verified,emit,license_id
from teacher_non_template_probes_v1 import PROBES
from huggingface_hub import HfApi
from lena_teacher_lexical_seed_v2 import prompt,hit
from lena_teacher_lexical_seed_v3 import corpus,selected
from teacher_context_seed_v1 import corpus as context_corpus
from traininglab_checkpoint_v1 import save,load,corpus_digest
REVS={'olmicro275':'04437a6ce781aa9fbd3063f74d372cf7e1999c06','olmicro450':'24b0186980af347b9bad0ffc5b43363fef50892b','olmicro810':'20b0f7e2f60945e1c301a59587f093e934395854'}
class Adapter(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__();self.base=base
        self.a=nn.Linear(base.in_features,rank,bias=False);self.b=nn.Linear(rank,base.out_features,bias=False)
        nn.init.zeros_(self.b.weight);self.scale=2.
    def forward(self,x):return self.base(x)+self.b(self.a(x))*self.scale
def run(key,arm):
    assert key=='olmicro275' and arm=='authored'
    torch.set_num_threads(2);torch.manual_seed(762);rng=np.random.default_rng(762)
    data=selected(corpus())
    ctx=context_corpus();fit=data['fit']+ctx['fit']
    if arm=='distilled':
        from lena_teacher_distill_v1 import teacher_targets
        with tempfile.TemporaryDirectory() as tw:fit=teacher_targets(fit,tw)
        import gc
        gc.collect()
    register()
    repo=CATALOG[key];rev=REVS[key];m=HfApi(token=False).model_info(repo,revision=rev,files_metadata=True)
    assert m.sha==rev and license_id(m)=='apache-2.0' and not m.gated and not m.private
    with tempfile.TemporaryDirectory() as w:
        names=[s.rfilename for s in m.siblings if '/' not in s.rfilename and s.rfilename.endswith(('.json','.safetensors','.model','.txt','.jinja','.tiktoken'))]
        assert 'config.json' in names and 'model.safetensors' in names
        total=sum(s.size for s in m.siblings if s.rfilename in names);assert total<2*1024**3
        files={n:verified(repo,m,n,w,2*1024**3) for n in names}
        folder=files['config.json'].parent
        cfg=json.loads(files['config.json'].read_text());assert cfg['model_type']=='olmicro'
        # The model repo's Python files are deliberately not fetched or executed.
        tok=AutoTokenizer.from_pretrained(folder,trust_remote_code=False,local_files_only=True)
        net=AutoModelForCausalLM.from_pretrained(folder,trust_remote_code=False,local_files_only=True,use_safetensors=True,dtype=torch.float32)
        assert type(net).__module__.startswith('transformers_plugin.')
        assert tok.eos_token_id is not None

        # Build exactly the original adapter architecture, then load the
        # existing artifact rather than training a new model.
        for p in net.parameters():p.requires_grad_(False)
        count=0
        for layer in net.model.layers[-2:]:
            for name,mod in list(layer.named_modules()):
                if not isinstance(mod,nn.Linear) or name.rsplit('.',1)[-1] not in ('q_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):continue
                parent,_,attr=name.rpartition('.');target=layer.get_submodule(parent) if parent else layer
                setattr(target,attr,Adapter(mod));count+=1
        expected={n:p for n,p in net.named_parameters() if p.requires_grad}
        identity=dict(model=key,revision=rev,corpus_sha256=corpus_digest(fit),epoch=2,rank=8,scale=2)
        root=pathlib.Path(os.environ['TRAININGLAB_RESTORE'])
        assert identity['corpus_sha256']=='cb97eea86f649a6ff5df7cb308a6e7319019278d2ab1bf5ad2ac830f0256478d'
        manifest=json.loads((root/'manifest.json').read_text())
        assert manifest['sha256']=='6489117d40d3e3cd9b038ff4abee02d88938ee3b48bd4be3e98cf2d75a3c74ef'
        restored=load(root,identity,expected)
        # Keep same adapter architecture with zero B weights for matched base.
        baseline={n:torch.zeros_like(v) for n,v in expected.items() if n.endswith('.b.weight')}
        with torch.no_grad():
            for n,p in expected.items():p.copy_(restored[n])
        assert all(torch.equal(p.detach().cpu(),restored[n]) for n,p in expected.items())
        net.eval()
        def evaluate(arm):
            hits=valid=0;lat=[];families={}
            for i,(level,q,yes,no) in enumerate(PROBES):
                row=dict(level=level,question=q)
                x=tok(prompt(row),return_tensors='pt',add_special_tokens=False)
                t=time.perf_counter()
                with torch.inference_mode():
                    z=net.generate(**x,max_new_tokens=32,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
                ans=tok.decode(z[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip().split('\n')[0]
                lat.append((time.perf_counter()-t)*1000)
                ok=bool(ans) and len(ans.split())<=32
                good=bool(ok and re.search(yes,ans,re.I) and (no is None or not re.search(no,ans,re.I)))
                family=('context' if i<5 else 'unknown' if i<10 else 'grammar' if i<15 else 'dialogue' if i<19 else 'lexical')
                g=families.setdefault(family,[0,0]);g[0]+=int(good);g[1]+=1
                hits+=good;valid+=ok
                # Original authored prompts only, no user data; log response
                # for later human inspection, not automatic training.
                emit(event='teacher_probe',arm=arm,id=i,pass_proxy=good,reply=ans)
            emit(experiment='teacher_non_template_v1',arm=arm,probes=len(PROBES),hits=hits,valid=valid,by_family=families,p95_ms=float(np.percentile(lat,95)),release_eligible=False,scope='new authored non-template regex probes; not independent human review; no fitting')
        with torch.no_grad():
            for n,v in baseline.items():expected[n].copy_(v)
        evaluate('matched_base')
        with torch.no_grad():
            for n,v in restored.items():expected[n].copy_(v)
        evaluate('restored')
if __name__=='__main__':run('olmicro275','authored')
