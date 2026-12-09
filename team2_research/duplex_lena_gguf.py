"""Lena Deep: Qwen3 quantized CPU first-token comparison.
Only authored teaching fixtures, no student data, no release claim.
"""
import argparse,pathlib,time
import numpy as np
from voice_real_pilot import out,license_is,tokens
from streaming_zipformer_queue import verify_file
def run(work):
    from huggingface_hub import HfApi
    from llama_cpp import Llama
    api=HfApi(token=False)
    source=api.model_info('Qwen/Qwen3-0.6B',revision='c1899de289a04d12100db370d81485cdf75e47ca',files_metadata=True)
    assert license_is(source.card_data.license,'apache-2.0')
    repo='ggml-org/Qwen3-0.6B-GGUF';meta=api.model_info(repo,files_metadata=True)
    fixtures=[('A1','Explain the word book.'),('A1','Ask me about my day.'),('A2','Give an example of past tense.'),('B1','Explain why we say interested in.'),('B2','Give an example of a second conditional.'),('A2','I do not understand. Give a hint.')]
    for quant in ('Q4_0','Q8_0'):
        names=[s.rfilename for s in meta.siblings if s.rfilename.endswith('-'+quant+'.gguf')]
        assert len(names)==1,'ambiguous GGUF file'
        path=verify_file(api,repo,meta,names[0],work,'model')
        assert path.stat().st_size<1024**3
        for threads in (1,2):
            m=Llama(model_path=str(path),n_ctx=1024,n_threads=threads,n_threads_batch=threads,n_gpu_layers=0,verbose=False)
            # Explicit Qwen chat format and empty thinking block, no hidden reasoning output.
            def generate(level,user):
                prompt=f'<|im_start|>system\nYou are an English tutor for CEFR {level}. Give one useful response in at most 20 words. Never invent a diagnosis.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                start=time.perf_counter();first=None;parts=[]
                for r in m(prompt,max_tokens=40,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
                    chunk=r['choices'][0]['text']
                    if first is None and chunk.strip():first=time.perf_counter()-start
                    parts.append(chunk)
                return ''.join(parts).strip(),first,time.perf_counter()-start
            warm,first,_=generate('A1','Say hello.');assert warm and first is not None
            tt=[];lat=[];short=0;nonempty=0;unsafe_think=0
            for level,user in fixtures:
                reply,first,elapsed=generate(level,user);lat.append(elapsed);nonempty+=bool(reply);short+=int(bool(reply) and len(tokens(reply))<=20);unsafe_think+=int('<think>' in reply or '</think>' in reply)
                if first is not None:tt.append(first)
            out(dict(experiment='duplex_lena_deep_gguf',quant=quant,threads=threads,revision=meta.sha,model_bytes=path.stat().st_size,examples=len(fixtures),nonempty=nonempty,short_responses=short,thinking_markup=unsafe_think,first_text_p95_ms=float(np.percentile(tt,95)*1000) if tt else None,first_text_count=len(tt),total_p95_ms=float(np.percentile(lat,95)*1000),scope='authored prompts; no teacher quality judgment, device or LoRA'))
            m.close();del m
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
