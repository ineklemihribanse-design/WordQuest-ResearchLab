"""Olmicro 275M/450M response-only LoRA pilot. CPU fallback, pinned official
architecture plugin, verified safetensors, grouped authored lexical split.
No model export, no user data, no production inference."""
import argparse,hashlib,json,pathlib,re,tempfile,time,resource
import numpy as np
import torch
from torch import nn
from transformers_plugin import register
from transformers import AutoTokenizer,AutoModelForCausalLM
from nextgen_candidate_admission import CATALOG,verified,emit,license_id
from huggingface_hub import HfApi
from lena_teacher_lexical_seed_v2 import corpus,prompt,hit
REVS={'olmicro275':'04437a6ce781aa9fbd3063f74d372cf7e1999c06','olmicro450':'24b0186980af347b9bad0ffc5b43363fef50892b'}
class Adapter(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__();self.base=base
        self.a=nn.Linear(base.in_features,rank,bias=False);self.b=nn.Linear(rank,base.out_features,bias=False)
        nn.init.zeros_(self.b.weight);self.scale=2.
    def forward(self,x):return self.base(x)+self.b(self.a(x))*self.scale
def run(key):
    torch.set_num_threads(2);torch.manual_seed(762);rng=np.random.default_rng(762)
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
        data=corpus()
        # Fixed grouped lexical holdout, with only a single representative per task
        # in evaluation to avoid inflated sample sizes.
        def sample(split,n):
            rows=data[split];ix=rng.permutation(len(rows));seen=set();out=[]
            for i in ix:
                r=rows[i];k=(r['family'],r['word'])
                if split!='fit' and k in seen:continue
                out.append(r);seen.add(k)
                if len(out)==n:break
            return out
        fit=sample('fit',256);cal=sample('cal',24);dev=sample('dev',36)
        assert len(fit)==256 and len(cal)>=8 and len(dev)>=12
        def evaluate(rows,phase,split):
            net.eval();hits=valid=0;lat=[]
            with torch.inference_mode():
                for r in rows:
                    x=tok(prompt(r),return_tensors='pt',add_special_tokens=False);t=time.perf_counter()
                    z=net.generate(**x,max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
                    reply=tok.decode(z[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip().split('\n')[0]
                    lat.append((time.perf_counter()-t)*1000)
                    ok=bool(reply) and len(reply.split())<=24;valid+=ok;hits+=ok and hit(r,reply)
            emit(experiment='olmicro_teacher_lora_pilot',model=key,phase=phase,split=split,records=len(rows),concept_hits=int(hits),valid=int(valid),concept_accuracy=hits/len(rows),p95_ms=float(np.percentile(lat,95)),release_eligible=False,scope='authored lexical concept proxy, heldout words; not human CEFR or dialogue quality')
        evaluate(cal,'base','cal');evaluate(dev,'base','dev')
        for p in net.parameters():p.requires_grad_(False)
        count=0
        for layer in net.model.layers[-2:]:
            for name,mod in list(layer.named_modules()):
                if not isinstance(mod,nn.Linear) or name.rsplit('.',1)[-1] not in ('q_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):continue
                parent,_,attr=name.rpartition('.');target=layer.get_submodule(parent) if parent else layer
                setattr(target,attr,Adapter(mod));count+=1
        params=[p for p in net.parameters() if p.requires_grad]
        assert count>=4 and 0<sum(p.numel() for p in params)<1_000_000
        emit(event='olmicro_adapter_fit',model=key,revision=rev,adapters=count,trainable=sum(p.numel() for p in params),records=len(fit),source_bytes=total)
        opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=.01)
        def encode(r):
            x=tok(prompt(r),add_special_tokens=False).input_ids
            y=tok(' '+r['answer'],add_special_tokens=False).input_ids+[tok.eos_token_id]
            assert len(x)+len(y)<=96
            return x+y,[-100]*len(x)+y
        net.train()
        for ep in range(2):
            total_loss=0.
            for step,i in enumerate(rng.permutation(len(fit))):
                ids,labels=encode(fit[i]);x=torch.tensor([ids]);y=torch.tensor([labels])
                loss=net(input_ids=x,labels=y,use_cache=False).loss;assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();total_loss+=float(loss.detach())
                if (step+1)%64==0:emit(event='olmicro_train_progress',model=key,epoch=ep+1,records=step+1,mean_loss=total_loss/(step+1))
            emit(event='olmicro_epoch',model=key,epoch=ep+1,loss=total_loss/len(fit))
        evaluate(cal,'adapted','cal');evaluate(dev,'adapted','dev')
        emit(event='olmicro_complete',model=key,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,release_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',choices=REVS,required=True);run(p.parse_args().key)
