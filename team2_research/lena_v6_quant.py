"""Qwen quality diagnosis: pinned same conversion repo F16/Q4_0/Q8_0,
canonical upstream chat template vs old manual template; reset per request.
Original authored 24 prior diagnostic cases, not a new independent teacher gold.
"""
import argparse,pathlib,re,time,collections,hashlib
import numpy as np
from huggingface_hub import HfApi
from voice_real_pilot import out,license_is,tokens
from streaming_zipformer_queue import verify_file
from lena_v3_teacher_proxy import CASES
from reliability_v5 import lower

def run(work,size,quant):
    from llama_cpp import Llama
    from transformers import AutoTokenizer
    api=HfApi(token=False);repo='second-state/Qwen3-0.6B-GGUF' if size=='0.6B' else 'ggml-org/Qwen3-1.7B-GGUF'
    m=api.model_info(repo,files_metadata=True)
    assert license_is(m.card_data.license,'apache-2.0')
    upstream='Qwen/Qwen3-'+size
    origin=api.model_info(upstream,files_metadata=True);assert license_is(origin.card_data.license,'apache-2.0')
    card=verify_file(api,repo,m,'README.md',work,'model').read_text()
    if size=='0.6B':assert upstream in card
    src=origin.sha
    avail={s.rfilename for s in origin.siblings}
    names=[n for n in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','chat_template.jinja','config.json','special_tokens_map.json') if n in avail]
    f={n:verify_file(api,upstream,origin,n,work,'model') for n in names}
    tok=AutoTokenizer.from_pretrained(f['tokenizer_config.json'].parent,local_files_only=True,trust_remote_code=False)
    n='Qwen3-'+size+'-'+quant+'.gguf';p=verify_file(api,repo,m,n,work,'model')
    assert p.stat().st_size<3*1024**3
    llm=Llama(model_path=str(p),n_ctx=1536,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    for fmt in ('canonical','canonical_reference'):
        total=collections.defaultdict(lambda:[0,0]);lat=[];first=[];empty=length_stop=markup=forbidden=short=0
        for level,kind,q,must,forbid,note in CASES:
            system=f'You are a helpful English tutor for CEFR {level}. Give one useful response in at most 25 words. Do not invent learning history or pronunciation diagnoses.'
            if fmt=='canonical_reference':system+=' Use this verified reference when relevant: '+note
            if fmt=='manual':prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            else:prompt=tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':q}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            # Confirm tokenizer agreement without leaking generated text.
            upstream=tok.encode(prompt,add_special_tokens=False)
            gg=llm.tokenize(prompt.encode(),add_bos=False,special=True)
            assert upstream==gg,'GGUF and upstream tokenizer IDs mismatch'
            llm.reset();start=time.perf_counter();f=None;parts=[];finish=None
            for item in llm(prompt,max_tokens=96,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
                ch=item['choices'][0];z=ch['text'];parts.append(z)
                if f is None and z.strip():f=time.perf_counter()-start
                if ch.get('finish_reason'):finish=ch['finish_reason']
            reply=''.join(parts).strip();lat.append(time.perf_counter()-start)
            if f is not None:first.append(f)
            empty+=not bool(reply);length_stop+=finish=='length';bad_markup='<think>' in reply or '</think>' in reply
            markup+=bad_markup;bad=bool(re.search(forbid,reply,re.I));forbidden+=bad;short+=bool(reply) and len(tokens(reply))<=25
            good=bool(reply and re.search(must,reply,re.I) and not bad and not bad_markup)
            total[kind][0]+=good;total[kind][1]+=1
        passed=sum(x[0] for x in total.values());out(dict(experiment='lena_v6_alternative_quant',size=size,provider=repo,quant=quant,template=fmt,tokenizer_revision=src,conversion_revision=m.sha,cases=len(CASES),passed=passed,empty=int(empty),length_stops=int(length_stop),markup=int(markup),forbidden_pattern=int(forbidden),short=int(short),by_task=dict(total),first_p95_ms=float(np.percentile(first,95)*1000) if first else None,total_p95_ms=float(np.percentile(lat,95)*1000),lower_bound_if_independent=lower(passed,len(CASES)),scope='prior authored diagnostics; separate conversion providers, upstream weight revision not independently established; regex proxies, not human teaching quality',release_eligible=False))
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--size',choices=['0.6B','1.7B'],required=True);p.add_argument('--quant',choices=['Q4_K_M','Q5_K_M','Q6_K','Q8_0'],required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work,a.size,a.quant)
