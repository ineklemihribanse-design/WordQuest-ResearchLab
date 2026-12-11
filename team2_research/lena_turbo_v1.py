"""Lena Turbo V1: actual fixed Qwen CPU streaming, cold reset vs shared
prompt-prefix reuse vs conservative knowledge bypass. No speculative draft model,
no physical audio or device claims."""
import json,pathlib,re,tempfile,time
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama,LlamaGrammar
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
from lena_cefr_model_compare import prompt
from lena_knowledge_router_v1 import Knowledge
TASKS=[
 ('What is the plural of child?',r'\bchildren\b'),('What is the past tense of go?',r'\bwent\b'),
 ('Define enormous.',r'\b(?:large|big|huge)\b'),('What is the opposite of hot?',r'\bcold\b'),
 ('What is the comparative form of tall?',r'\btaller\b'),('What is the plural of mouse?',r'\bmice\b'),
 ('What does purchase mean?',r'\bbuy\b'),('What is the past tense of eat?',r'\bate\b'),
 ('Ask me about my morning.',r'\?'),('Ask me what food I like.',r'\?'),
 ('Help me practise introducing myself.',r'\b(?:name|hello|hi|introduce)\b'),
 ('Give an example of a past event.',r'\b(?:went|played|visited|ate|saw|was|were|had|did|worked|studied)\b'),
 ('What does zorb mean?',r'\b(?:unknown|not know|not sure|unfamiliar|not a word)\b'),
 ('What does light mean in physics?',r'\b(?:energy|wave|radiation|visible)\b'),
 ('Let us practise ordering food.',r'\b(?:order|food|menu|eat|meal|restaurant)\b'),
 ('Ask me about my favorite hobby.',r'\?')]
def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def run(work):
    api=HfApi(token=False);origin=api.model_info('Qwen/Qwen3-0.6B',revision='c1899de289a04d12100db370d81485cdf75e47ca')
    assert license_is(origin.card_data.license,'apache-2.0') and not origin.gated and not origin.private
    repo='ggml-org/Qwen3-0.6B-GGUF';rev='afe8ad3577aa22500b3cd1c880f153b3b0e1cae8'
    m=api.model_info(repo,revision=rev,files_metadata=True);assert m.sha==rev
    names=[s.rfilename for s in m.siblings if s.rfilename.endswith('-Q8_0.gguf')];assert len(names)==1
    p=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(p),n_ctx=1536,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    k=Knowledge()
    grammar=LlamaGrammar.from_string('root ::= [A-Za-z] tail{0,239}\ntail ::= [A-Za-z0-9 .,!?;:()] | "-" | "\x27"',verbose=False)
    def generate(q):
        start=time.perf_counter();first=None;sentence=None;text=''
        for x in llm(prompt('A2',q,'guided'),max_tokens=40,temperature=0,grammar=grammar,stream=True,stop=['<|im_end|>','<|endoftext|>']):
            text+=x['choices'][0]['text']
            if first is None and text.strip():first=(time.perf_counter()-start)*1000
            if sentence is None and re.search(r'[.!?](?:\s|$)',text):sentence=(time.perf_counter()-start)*1000
        return text.strip(),first,sentence,(time.perf_counter()-start)*1000
    results={}
    for arm in ('cold_reset','prefix_reuse','knowledge_router'):
        llm.reset();generate('Ask me about my day.');rows=[]
        for q,expected in TASKS:
            if arm=='cold_reset':llm.reset()
            start=time.perf_counter();fact=k.route(q,final=True,confirmed=True) if arm=='knowledge_router' else None
            if fact:
                reply=fact['reply'];first=sentence=total=(time.perf_counter()-start)*1000
            else:reply,first,sentence,total=generate(q)
            valid=bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 .,!?;:'()\-]{0,239}",reply)) and bool(re.search(r'[.!?]$',reply))
            rows.append(dict(reply=reply,first=first,sentence=sentence,total=total,valid=valid,hit=bool(valid and re.search(expected,reply,re.I)),bypass=bool(fact)))
        results[arm]=rows
        metric=lambda key:float(np.percentile([x[key] for x in rows if x[key] is not None],95)) if any(x[key] is not None for x in rows) else None
        emit(experiment='lena_turbo_v1',arm=arm,fixtures=len(rows),valid=sum(x['valid'] for x in rows),concept_hits=sum(x['hit'] for x in rows),bypass=sum(x['bypass'] for x in rows),first_p95_ms=metric('first'),sentence_p95_ms=metric('sentence'),full_p95_ms=metric('total'),same_as_cold=sum(x['reply']==y['reply'] for x,y in zip(rows,results['cold_reset'])),revision=rev,release_eligible=False,scope='16 authored requests; actual CPU inference, automatic llama.cpp prefix reuse; sentence timing diagnostic only, no early playback or actual mobile')
    llm.close()
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
