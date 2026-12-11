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
        def evaluate(rows,phase,split):
            net.eval();hits=valid=0;lat=[]
            with torch.inference_mode():
                for r in rows:
                    x=tok(prompt(r),return_tensors='pt',add_special_tokens=False);t=time.perf_counter()
                    z=net.generate(**x,max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
                    reply=tok.decode(z[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip().split('\n')[0]
                    lat.append((time.perf_counter()-t)*1000)
                    ok=bool(reply) and len(reply.split())<=24;valid+=ok;hits+=ok and hit(r,reply)
            emit(experiment='olmicro_lowbit_training',model=key,arm=arm,phase=phase,split=split,records=len(rows),concept_hits=int(hits),valid=int(valid),concept_accuracy=hits/len(rows),p95_ms=float(np.percentile(lat,95)),release_eligible=False,scope='authored lexical concept proxy, heldout words; not human CEFR or dialogue quality')
        evaluate(data['fresh'],'base','fresh')
        evaluate(ctx['fresh'],'base','context_fresh')
        for p in net.parameters():p.requires_grad_(False)
        count=0
        for layer in net.model.layers[-2:]:
            for name,mod in list(layer.named_modules()):
                if not isinstance(mod,nn.Linear) or name.rsplit('.',1)[-1] not in ('q_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):continue
                parent,_,attr=name.rpartition('.');target=layer.get_submodule(parent) if parent else layer
                setattr(target,attr,Adapter(mod));count+=1
        params=[p for p in net.parameters() if p.requires_grad]
        assert count>=4 and 0<sum(p.numel() for p in params)<2_000_000
        emit(event='olmicro_adapter_fit',model=key,arm=arm,revision=rev,adapters=count,trainable=sum(p.numel() for p in params),records=len(fit),source_bytes=total)
        opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=.01)
        def encode(r):
            x=tok(prompt(r),add_special_tokens=False).input_ids
            y=tok(' '+r['answer'],add_special_tokens=False).input_ids+[tok.eos_token_id]
            assert len(x)+len(y)<=160
            return x+y,[-100]*len(x)+y
        identity=dict(model=key,revision=rev,corpus_sha256=corpus_digest(fit),epoch=2,rank=8,scale=2)
        expected={n:p for n,p in net.named_parameters() if p.requires_grad}
        if os.environ.get('TRAININGLAB_RESTORE'):
            restored=load(os.environ['TRAININGLAB_RESTORE'],identity,expected)
            with torch.no_grad():
                for n,p in expected.items():p.copy_(restored[n])
        net.train()
        for ep in range(0 if os.environ.get('TRAININGLAB_RESTORE') else 2):
            total_loss=0.
            for step,i in enumerate(rng.permutation(len(fit))):
                ids,labels=encode(fit[i]);x=torch.tensor([ids]);y=torch.tensor([labels])
                loss=net(input_ids=x,labels=y,use_cache=False).loss;assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();total_loss+=float(loss.detach())
                if (step+1)%64==0:emit(event='olmicro_train_progress',model=key,arm=arm,epoch=ep+1,records=step+1,mean_loss=total_loss/(step+1))
            emit(event='olmicro_epoch',model=key,epoch=ep+1,loss=total_loss/len(fit))
        evaluate(data['fresh'],'adapted','fresh')
        evaluate(ctx['fresh'],'adapted','context_fresh')
        root=pathlib.Path(os.environ['TRAININGLAB_OUT'])
        manifest=save(root,expected,identity)
        restored=load(root,identity,expected)
        assert all(torch.equal(v.detach().cpu(),restored[k]) for k,v in expected.items())
        emit(experiment='traininglab_teacher_adapter',manifest=manifest,fit_records=len(fit),context_fit=len(ctx['fit']),context_fresh=len(ctx['fresh']),release_eligible=False,scope='research adapter only; no optimizer state or exact resume; finite CI retention')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',choices=REVS,required=True);p.add_argument('--arm',choices=['authored','distilled'],required=True);a=p.parse_args();run(a.key,a.arm)
