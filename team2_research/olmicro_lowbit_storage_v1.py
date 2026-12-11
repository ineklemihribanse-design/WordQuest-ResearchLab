"""Olmicro expanded matched teacher adaptation and filtered offline distillation. CPU fallback, pinned official
architecture plugin, verified safetensors, grouped authored lexical split.
Local merged FP16 baseline and groupwise signed INT8/INT4 weight storage round-trip. No quantized compute or mobile claim."""
import argparse,hashlib,json,pathlib,re,tempfile,time,resource
import numpy as np
import torch
from torch import nn
from transformers_plugin import register
from transformers import AutoTokenizer,AutoModelForCausalLM
from nextgen_candidate_admission import CATALOG,verified,emit,license_id
from huggingface_hub import HfApi
from lena_teacher_lexical_seed_v2 import prompt,hit
from lena_teacher_lexical_seed_v3 import corpus,selected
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
    fit=data['fit']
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
            assert len(x)+len(y)<=96
            return x+y,[-100]*len(x)+y
        net.train()
        for ep in range(2):
            total_loss=0.
            for step,i in enumerate(rng.permutation(len(fit))):
                ids,labels=encode(fit[i]);x=torch.tensor([ids]);y=torch.tensor([labels])
                loss=net(input_ids=x,labels=y,use_cache=False).loss;assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();total_loss+=float(loss.detach())
                if (step+1)%64==0:emit(event='olmicro_train_progress',model=key,arm=arm,epoch=ep+1,records=step+1,mean_loss=total_loss/(step+1))
            emit(event='olmicro_epoch',model=key,epoch=ep+1,loss=total_loss/len(fit))
        evaluate(data['fresh'],'adapted','fresh')
        from safetensors.torch import save_file,load_file
        from lena_knowledge_v2 import KnowledgeV2
        import gc
        def outputs(model,rows):
            model.eval();out=[];times=[]
            with torch.inference_mode():
                for r in rows:
                    x=tok(prompt(r),return_tensors='pt',add_special_tokens=False)
                    start=time.perf_counter()
                    z=model.generate(**x,max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
                    times.append((time.perf_counter()-start)*1000)
                    out.append(tok.decode(z[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip().split('\n')[0])
            return out,times
        probe=data['fresh']
        expected,times=outputs(net,probe)
        root=pathlib.Path(w)/'local_roundtrip';root.mkdir()
        ap=root/'adapter.safetensors'
        adapter={n:p.detach().cpu().contiguous().clone() for n,p in net.named_parameters() if p.requires_grad}
        assert adapter and all('.a.weight' in n or '.b.weight' in n for n in adapter)
        save_file(adapter,str(ap),metadata={'base_revision':rev,'rank':'8','scale':'2','research_only':'true'})
        sha=hashlib.sha256(ap.read_bytes()).hexdigest()
        with torch.no_grad():
            for n,p in net.named_parameters():
                if n in adapter:p.zero_()
            restored=load_file(str(ap))
            assert set(restored)==set(adapter)
            for n,p in net.named_parameters():
                if n in restored:p.copy_(restored[n])
        reloaded,_=outputs(net,probe)
        assert reloaded==expected
        emit(experiment='olmicro_adapter_roundtrip',model=key,revision=rev,adapter_bytes=ap.stat().st_size,adapter_sha256=sha,probes=len(probe),exact_text_matches=sum(x==y for x,y in zip(expected,reloaded)),release_eligible=False,scope='same local model and restored adapter; no distribution')
        # Merge low-rank deltas into base, then serialize with FP16 storage.
        merged=0
        with torch.no_grad():
            for layer in net.model.layers[-2:]:
                for name,mod in list(layer.named_modules()):
                    if not isinstance(mod,Adapter):continue
                    mod.base.weight.add_((mod.b.weight@mod.a.weight)*mod.scale)
                    parent,_,attr=name.rpartition('.')
                    setattr(layer.get_submodule(parent) if parent else layer,attr,mod.base)
                    merged+=1
        assert merged==count
        merge_out,mt=outputs(net,probe)
        emit(experiment='olmicro_merge_probe',probes=len(probe),exact_text_matches=sum(x==y for x,y in zip(expected,merge_out)),concept_hits=sum(hit(r,v) for r,v in zip(probe,merge_out)),p95_ms=float(np.percentile(mt,95)),release_eligible=False)
        # Store FP16 parameters; reload in FP32, so no claimed FP16 CPU acceleration.
        fp16=root/'merged_fp16'
        net.to(torch.float16)
        net.save_pretrained(fp16,safe_serialization=True,max_shard_size='2GB')
        tok.save_pretrained(fp16)
        saved=sum(p.stat().st_size for p in fp16.glob('*.safetensors'))
        assert saved>0
        del net,adapter,restored,params,opt,mod,p
        gc.collect()
        net=AutoModelForCausalLM.from_pretrained(fp16,trust_remote_code=False,local_files_only=True,use_safetensors=True,dtype=torch.float32)
        compressed,ct=outputs(net,probe)
        emit(experiment='olmicro_fp16_storage_roundtrip',model=key,revision=rev,bytes=saved,base_source_bytes=total,probes=len(probe),exact_text_matches=sum(x==y for x,y in zip(merge_out,compressed)),concept_hits=sum(hit(r,v) for r,v in zip(probe,compressed)),p95_ms=float(np.percentile(ct,95)),release_eligible=False,scope='FP16 storage with FP32 runtime, no Android export or real device')
        # Compare low-bit *storage* on exact same trained model. Dequantize
        # to FP32 for inference, not a claim of low-bit mobile kernels.
        import torch.nn.functional as F
        group=64
        def pack_state(state,bits):
            packed={};meta={}
            bound=127 if bits==8 else 7
            for name,value in state.items():
                w=value.detach().cpu()
                if w.is_floating_point() and w.ndim==2 and w.numel()>=1024:
                    rows,cols=w.shape;pad=(-cols)%group
                    z=F.pad(w.float(),(0,pad)).reshape(rows,-1,group)
                    scale=(z.abs().amax(dim=-1).clamp_min(1e-7)/bound).to(torch.float16)
                    scale=scale.clamp_min(torch.finfo(torch.float16).tiny)
                    q=(z/scale.float().unsqueeze(-1)).round().clamp(-bound,bound).to(torch.int8)
                    if bits==4:
                        u=(q.to(torch.int16)+8).to(torch.uint8)
                        q=(u[...,::2]|(u[...,1::2]<<4)).contiguous()
                    packed[name+'.q']=q.contiguous();packed[name+'.s']=scale.contiguous()
                    meta[name]=dict(kind='quant',rows=rows,cols=cols,bits=bits,group=group)
                else:
                    packed[name+'.raw']=(w.half() if w.is_floating_point() else w).contiguous().clone()
                    meta[name]=dict(kind='raw')
            return packed,meta
        def restore(model,packed,meta):
            state=model.state_dict()
            assert set(state)==set(meta)
            with torch.no_grad():
                for name,d in meta.items():
                    target=state[name]
                    if d['kind']=='raw':v=packed[name+'.raw']
                    else:
                        q=packed[name+'.q']
                        if d['bits']==4:
                            a=(q&15).to(torch.int8)-8;b=(q>>4).to(torch.int8)-8
                            q=torch.stack((a,b),dim=-1).flatten(-2)
                        v=(q.float()*packed[name+'.s'].float().unsqueeze(-1)).reshape(d['rows'],-1)[:,:d['cols']]
                    assert v.shape==target.shape and (not v.is_floating_point() or torch.isfinite(v).all())
                    target.copy_(v)
            return model
        # Test the actual nibble and scale layout on small nonmultiple matrices.
        demo={'probe':torch.linspace(-1,1,1050).reshape(15,70)}
        for bits in (8,4):
            ptest,mtest=pack_state(demo,bits)
            assert ptest['probe.q'].shape[-1]==(64 if bits==8 else 32)
            assert mtest['probe']['cols']==70 and ptest['probe.s'].shape==(15,2)
        del demo,ptest,mtest
        for bits in (8,4):
            # Reload the same FP16 checkpoint, never quantize INT4 from INT8.
            del net;gc.collect()
            net=AutoModelForCausalLM.from_pretrained(fp16,trust_remote_code=False,local_files_only=True,use_safetensors=True,dtype=torch.float32)
            packed,meta=pack_state(net.state_dict(),bits)
            qp=root/f'group64_int{bits}.safetensors';mp=root/f'group64_int{bits}.json'
            save_file(packed,str(qp),metadata={'base_revision':rev,'storage_only':'true','bits':str(bits),'group':'64'})
            mp.write_text(json.dumps(meta,sort_keys=True,separators=(',',':')))
            del packed,meta;gc.collect()
            packed=load_file(str(qp));meta=json.loads(mp.read_text())
            restore(net,packed,meta);del packed,meta;gc.collect()
            qout,qt=outputs(net,probe)
            nbytes=qp.stat().st_size+mp.stat().st_size
            emit(experiment='olmicro_lowbit_storage_v1',model=key,bits=bits,group=group,bytes=nbytes,fp16_bytes=saved,storage_reduction=1-nbytes/saved,probes=len(probe),exact_text_matches=sum(x==y for x,y in zip(compressed,qout)),concept_hits=sum(hit(r,v) for r,v in zip(probe,qout)),fp16_concept_hits=sum(hit(r,v) for r,v in zip(probe,compressed)),p95_ms=float(np.percentile(qt,95)),release_eligible=False,scope='groupwise packed storage, dequantized FP32 inference, reused authored lexical probes, no optimized runtime or Android package')
        emit(event='olmicro_complete',model=key,arm=arm,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,release_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',choices=REVS,required=True);p.add_argument('--arm',choices=['authored','distilled'],required=True);a=p.parse_args();run(a.key,a.arm)
