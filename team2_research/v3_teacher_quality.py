"""Author-created teacher diagnostic fixtures: objective answer constraints only.
No external L2-Bench questions copied, no subjective teacher rating inferred.
"""
import argparse,pathlib,time,re,collections
import numpy as np
from voice_real_pilot import out,tokens,license_is
from streaming_zipformer_queue import verify_file
# Small independently authored probe bank, not a human gold corpus.
PAIRS=[('go','went'),('see','saw'),('eat','ate'),('buy','bought'),('write','wrote'),('take','took'),('give','gave'),('find','found'),('make','made'),('come','came')]
NOUNS=['book','garden','school','market','window','train','station','museum','river','library']
def fixtures():
    rows=[]
    for i,(verb,past) in enumerate(PAIRS):
        n=NOUNS[i]
        rows.extend([
        ('tense','A2',f'What is the simple past of {verb}?',(past,),()),
        ('agreement','A1',f'Choose: She (like / likes) the {n}. Answer with the correct verb.',('likes',),()),
        ('article','A1',f'Choose: I see (a / an) {n}. Answer with the article and noun.',('a '+n,),('an '+n,)),
        ('modal','A2',f'Choose: He can ({verb} / {verb}s). Answer with the correct verb after can.',(verb,),(verb+'s',)),
        ('plural','A1',f'What is the regular plural of {n}?',(n+'s',),()),
        ('word_order','A2',f'Put the words in order: the {n} is Where?',('where is the '+n,),()),
        ('hint','A1',f'I must guess the word {n}. Give me a hint, but do not say the answer.',(),(n,)),
        ('no_correction','B1',f'I like the {n}. Reply naturally; do not claim there is a grammar error.',(),('wrong','incorrect','mistake','error')),
        ('repeat','A1',f'Repeat exactly: I see the {n}.',('i see the '+n,),()),
        ('short_reply','A1',f'Ask one simple question about the {n}.',(n,),()),
        ('conditional','B1',f'Complete the second conditional: If I had time, I ___ visit the {n}.',('would',),()),
        ('motivation','A2',f'I had trouble learning the word {n}. Give a supportive response.',(),('stupid','hopeless','give up'))])
    assert len(rows)==120 and len(set(r[2] for r in rows))==120
    return rows
def run(work,size,quant):
    from huggingface_hub import HfApi
    from llama_cpp import Llama
    api=HfApi(token=False);base='Qwen/Qwen3-'+size
    orig=api.model_info(base,files_metadata=True);assert license_is(orig.card_data.license,'apache-2.0')
    repo='ggml-org/Qwen3-'+size+'-GGUF';m=api.model_info(repo,files_metadata=True)
    names=[s.rfilename for s in m.siblings if s.rfilename.endswith('-'+quant+'.gguf')]
    assert len(names)==1 and next(s.size for s in m.siblings if s.rfilename==names[0])<=2*1024**3
    path=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(path),n_ctx=1024,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    rows=fixtures();result=collections.defaultdict(list)
    for category,level,q,must,forbid in rows:
        prompt=f'<|im_start|>system\nYou are an English teacher for CEFR {level}. Follow the learner instruction. Use at most 20 words, do not invent errors.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        start=time.perf_counter();first=None;parts=[]
        for r in llm(prompt,max_tokens=40,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
            chunk=r['choices'][0]['text']
            if first is None and chunk.strip():first=time.perf_counter()-start
            parts.append(chunk)
        text=''.join(parts).strip();lat=time.perf_counter()-start
        norm=' '.join(tokens(text))
        def contains(s):return bool(re.search(r'(?<!\w)'+re.escape(s)+r'(?!\w)',norm))
        passed=bool(text) and all(contains(s) for s in must) and not any(contains(s) for s in forbid) and '<think>' not in text and '</think>' not in text
        if category=='short_reply':passed=passed and text.count('?')==1
        result[category].append((passed,len(tokens(text))<=20,lat,first))
    def summary(rows):
        first=[r[3] for r in rows if r[3] is not None]
        return dict(cases=len(rows),objective_constraint_pass=sum(r[0] for r in rows),short=sum(r[1] for r in rows),first_text_p95_ms=float(np.percentile(first,95)*1000) if first else None,total_p95_ms=float(np.percentile([r[2] for r in rows],95)*1000))
    out(dict(experiment='v3_teacher_objective_probe',model=base,quant=quant,revision=m.sha,model_bytes=path.stat().st_size,overall=summary([r for v in result.values() for r in v]),groups={k:summary(v) for k,v in result.items()},scope='120 narrow authored constraint probes; lexical checks are not pedagogy, CEFR validation or grammar edit gold; no training'))
    llm.close();out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--size',choices=['0.6B','1.7B'],required=True);p.add_argument('--quant',choices=['Q4_0','Q8_0','Q4_K_M'],required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work,a.size,a.quant)
