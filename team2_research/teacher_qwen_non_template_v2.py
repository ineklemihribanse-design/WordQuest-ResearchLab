"""Matched Qwen alternatives on frozen non-template teacher probes; research only."""
import argparse,json,pathlib,re,tempfile,time
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama,LlamaGrammar
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
from teacher_non_template_probes_v1 import PROBES
def run(work,size):
    api=HfApi(token=False)
    orig={'0.6B':'c1899de289a04d12100db370d81485cdf75e47ca','1.7B':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'}[size]
    o=api.model_info('Qwen/Qwen3-'+size,revision=orig,files_metadata=True)
    assert o.sha==orig and license_is(o.card_data.license,'apache-2.0') and not o.private and not o.gated
    repo='ggml-org/Qwen3-'+size+'-GGUF';rev={'0.6B':'afe8ad3577aa22500b3cd1c880f153b3b0e1cae8','1.7B':'daeb8e2d528a760970442092f6bf1e55c3b659eb'}[size]
    m=api.model_info(repo,revision=rev,files_metadata=True);assert m.sha==rev and not m.private and not m.gated
    quant={'0.6B':'-Q8_0.gguf','1.7B':'-Q4_K_M.gguf'}[size]
    names=[x.rfilename for x in m.siblings if x.rfilename.endswith(quant)];assert len(names)==1
    p=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(p),n_ctx=1536,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    grammar=LlamaGrammar.from_string('root ::= [A-Za-z] tail{0,239}\ntail ::= [A-Za-z0-9 .,!?;:()] | "-" | "\x27"',verbose=False)
    for arm in ('direct','guided'):
        scores={};hits=valid=0;times=[]
        for i,(level,q,yes,no) in enumerate(PROBES):
            system=f'English tutor, level {level}. Give a short direct answer.'
            if arm=='guided':
                system+=' Read the entire request carefully. Respect corrections and which person or thing is asked about. If information is missing, say you do not know. Preserve meaning and correct only grammar if asked. Answer in English, at most 24 words.'
            q=q.replace('<',' ').replace('>',' ').replace('\n',' ')
            prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            llm.reset();t=time.perf_counter()
            reply=llm(prompt,max_tokens=64,temperature=0,stop=['<|im_end|>','<|endoftext|>'])['choices'][0]['text'].strip().split('\n')[0]
            times.append((time.perf_counter()-t)*1000)
            ok=bool(reply) and len(reply.split())<=32 and '<|' not in reply
            good=bool(ok and re.search(yes,reply,re.I) and (no is None or not re.search(no,reply,re.I)))
            family=('context' if i<5 else 'unknown' if i<10 else 'grammar' if i<15 else 'dialogue' if i<19 else 'lexical')
            g=scores.setdefault(family,[0,0]);g[0]+=int(good);g[1]+=1
            hits+=good;valid+=ok
            print(json.dumps(dict(event='teacher_qwen_probe',size=size,arm=arm,id=i,pass_proxy=good,reply=reply)),flush=True)
        print(json.dumps(dict(experiment='teacher_qwen_non_template_v2',model=size,arm=arm,probes=len(PROBES),hits=hits,valid=valid,by_family=scores,p95_ms=float(np.percentile(times,95)),release_eligible=False,scope='reused authored non-template probes, regex proxy, no human evaluation or device')),flush=True)
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--size',choices=['0.6B','1.7B'],required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w),a.size)
