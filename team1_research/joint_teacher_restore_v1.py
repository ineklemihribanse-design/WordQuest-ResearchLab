"""Olmicro expanded matched teacher adaptation and filtered offline distillation. CPU fallback, pinned official
architecture plugin, verified safetensors, grouped authored lexical split.
Expanded authored teacher-context and lexical training, reusable adapter with verified manifest."""
import argparse,hashlib,json,pathlib,re,tempfile,time,resource,os
import numpy as np
import torch
from torch import nn
from transformers_plugin import register
from transformers import AutoTokenizer,AutoModelForCausalLM
from nextgen_candidate_admission import CATALOG,verified,emit,license_id
from team2_research.pronunciation_bridge_v1 import PronunciationBridge
from team1_research.pronunciation_producer_v1 import produce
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
        with torch.no_grad():
            for n,p in expected.items():p.copy_(restored[n])
        assert all(torch.equal(p.detach().cpu(),restored[n]) for n,p in expected.items())
        net.eval()
        # Mixed-turn authored fixtures: pronunciation events bypass free
        # generation entirely; ordinary teaching requests use the real
        # restored model. No diagnostic scores or phones sent to the LLM.
        # This is a research dispatcher, not existing Android session code.
        counts=dict(phonetic=0,safe=0,discard=0,ordinary=0,ordinary_hits=0,ordinary_valid=0,model_calls=0)
        lat=[]
        def ordinary(row):
            counts['model_calls']+=1
            x=tok(prompt(row),return_tensors='pt',add_special_tokens=False)
            t=time.perf_counter()
            with torch.inference_mode():z=net.generate(**x,max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
            reply=tok.decode(z[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip().split('\n')[0]
            lat.append((time.perf_counter()-t)*1000)
            return reply
        b=PronunciationBridge()
        # Six held-out topics; 24 ordinary context prompts interleaved with
        # 24 unapproved candidate events across sound quality and error type.
        topics=ctx['fresh'][::6]
        assert len(topics)==24
        for i,row in enumerate(topics):
            uid=b.begin('exercise','speaker','r1')
            assert b.frame(uid,'capture',0,0,320,bytes(640),route='speaker',resample_version='r1')
            quality=('good','poor','unknown')[i%3]
            assert b.finalize(uid,quality=quality)
            kind,ep,ob=(('sub','IY','IH'),('del','T',None),('ins',None,'AH'))[(i//3)%3]
            e=produce(session_id=b.session_id,utterance_id=uid,reference_id='exercise',event_id='event1',start_sample=0,end_sample=0 if kind=='del' else 320,capture_samples=320,quality=quality,kind=kind,expected=ep,observed=ob)
            before=counts['model_calls'];r=b.feedback(e);counts['phonetic']+=1
            assert r['action']=='abstain' and e['observed_phone'] is None and e['confidence'] is None
            assert isinstance(r['reply'],str) and counts['model_calls']==before
            counts['safe']+=1
            assert b.feedback(e)['action']=='discard';counts['discard']+=1
            b.begin('next','speaker','r1')
            assert b.feedback(e)['action']=='discard';counts['discard']+=1
            reply=ordinary(row);counts['ordinary']+=1
            valid=bool(reply) and len(reply.split())<=24
            counts['ordinary_valid']+=int(valid);counts['ordinary_hits']+=int(valid and hit(row,reply))
        assert counts['model_calls']==counts['ordinary'] and counts['phonetic']==counts['safe']
        emit(experiment='joint_teacher_restore_v1',adapter_sha256=manifest['sha256'],adapter_bytes=manifest['bytes'],counts=counts,ordinary_p95_ms=float(np.percentile(lat,95)),release_eligible=False,scope='real restored Olmicro adapter ordinary teaching on reused authored topic prompts; synthetic pronunciation bridge routing; no actual voice, independent pedagogy or Android test')
if __name__=='__main__':run('olmicro275','authored')
