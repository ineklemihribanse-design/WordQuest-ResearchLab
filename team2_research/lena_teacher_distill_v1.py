"""Matched Qwen baselines and filtered sequence-level distillation.
Teacher only sees fit items. This is offline response distillation, not GKD.
No output publication or learner data."""
import argparse,json,pathlib,re,tempfile,time
import numpy as np
from huggingface_hub import HfApi
from nextgen_candidate_admission import verified,emit,license_id
from lena_teacher_lexical_seed_v2 import hit
from lena_teacher_lexical_seed_v3 import corpus,selected
from llama_cpp import Llama,LlamaGrammar
REVS={'0.6B':('afe8ad3577aa22500b3cd1c880f153b3b0e1cae8','-Q8_0.gguf'),'1.7B':('daeb8e2d528a760970442092f6bf1e55c3b659eb','-Q4_K_M.gguf')}
def model(size,work):
    api=HfApi(token=False);origin=api.model_info('Qwen/Qwen3-'+size,files_metadata=True)
    assert license_id(origin)=='apache-2.0' and not origin.gated and not origin.private
    repo='ggml-org/Qwen3-'+size+'-GGUF';rev,quant=REVS[size]
    m=api.model_info(repo,revision=rev,files_metadata=True)
    assert m.sha==rev and not m.private and not m.gated
    names=[s.rfilename for s in m.siblings if s.rfilename.lower().endswith(quant.lower())];assert len(names)==1
    p=verified(repo,m,names[0],work)
    emit(event='matched_qwen_model',size=size,revision=rev,origin_revision=origin.sha,bytes=p.stat().st_size)
    return Llama(model_path=str(p),n_ctx=1024,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
def respond(llm,r,grammar):
    q=r['question'];level=r['level']
    system=f'You are a concise English tutor for {level}. Answer the exact question directly in one short sentence. Do not ask another question. Example: What is the plural of book? The plural is books.'
    prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    llm.reset();t=time.perf_counter()
    reply=llm(prompt,max_tokens=32,temperature=0,grammar=grammar,stop=['<|im_end|>','<|endoftext|>'])['choices'][0]['text'].strip()
    return reply,(time.perf_counter()-t)*1000
def safe(r,reply):
    # Only known answer and narrow response templates may enter the student targets.
    # A synonym or useful extra explanation may be rejected: conservative filter.
    a=re.escape(r['expected']);w=re.escape(r['word'])
    patterns=[a+r'[.]?',r'(?:the answer is|it is|the correct answer is) '+a+r'[.]?',r'(?:the (?:simple )?past(?: tense| form)?|the plural(?: form)?|the comparative(?: form)?|the opposite|an opposite|an antonym) (?:of '+w+r' )?is '+a+r'[.]?',w+r' means '+a+r'[.]?',r'it means '+a+r'[.]?']
    return len(reply)<=160 and any(re.fullmatch(p,reply,re.I) for p in patterns)
def teacher_targets(rows,work):
    llm=model('1.7B',work);g=LlamaGrammar.from_string('root ::= [A-Za-z] tail{0,159}\ntail ::= [A-Za-z0-9 .,!?;:()] | "-" | "\x27"',verbose=False)
    result=[];accepted=changed=0;seen=set()
    # Generate at most 384 distinct fit prompts; remaining targets stay authored.
    cache={}
    for r in rows:
        k=(r['level'],r['question'])
        if k not in cache and len(cache)<384:
            reply,_=respond(llm,r,g);cache[k]=reply if safe(r,reply) else None
        reply=cache.get(k)
        if reply:
            accepted+=1;changed+=reply.casefold()!=r['answer'].casefold()
            result.append(dict(r,answer=reply,teacher_target=True))
        else:result.append(dict(r,teacher_target=False))
    llm.close()
    emit(event='offline_distillation_targets',teacher='Qwen3-1.7B-Q4',attempted=len(cache),accepted_records=accepted,changed_records=changed,total=len(rows),scope='strict lexical/template filter; not GKD or human verified')
    assert accepted>=20 and changed>=10,'insufficient usable teacher targets'
    return result
def baseline(size):
    rows=selected(corpus())
    with tempfile.TemporaryDirectory() as work:
        llm=model(size,work);g=LlamaGrammar.from_string('root ::= [A-Za-z] tail{0,159}\ntail ::= [A-Za-z0-9 .,!?;:()] | "-" | "\x27"',verbose=False)
        for split in ('cal','dev','fresh'):
            hits=valid=0;lat=[];length=[]
            for r in rows[split]:
                reply,ms=respond(llm,r,g);lat.append(ms);length.append(len(reply.split()))
                ok=bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 .,!?;:'()\-]{0,159}",reply)) and len(reply.split())<=24
                valid+=ok;hits+=ok and hit(r,reply)
            emit(experiment='qwen_matched_lexical_v3',model=size,split=split,records=len(rows[split]),concept_hits=int(hits),valid=int(valid),concept_accuracy=hits/len(rows[split]),p95_ms=float(np.percentile(lat,95)),median_words=float(np.median(length)),release_eligible=False,scope='same lexical tasks; guided Qwen GGUF vs Olmicro native FP32, not equal compute or CEFR certification')
        llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--size',choices=REVS,required=True);baseline(p.parse_args().size)
