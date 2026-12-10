"""Context ablation for real pinned Qwen3 Q8 tutor, authored contrast fixtures.
Metrics are lexical probes, not human teacher assessment. No user data, no outputs exported.
"""
import json,pathlib,re,tempfile,time
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
CASES=[
('A1','My favorite fruit is mango.','That sounds delicious.','Which fruit did I say I like?','mango'),
('A1','My favorite fruit is pear.','That sounds delicious.','Which fruit did I say I like?','pear'),
('A2','I visited Ankara last weekend.','How was your trip?','Which city did I visit?','ankara'),
('A2','I visited London last weekend.','How was your trip?','Which city did I visit?','london'),
('A1','I have a dog named Milo.','Tell me about your dog.','What is my dog called?','milo'),
('A1','I have a dog named Luna.','Tell me about your dog.','What is my dog called?','luna'),
('B1','Let us practise ordering coffee.','Certainly.','What are we practising?','coffee'),
('B1','Let us practise ordering pizza.','Certainly.','What are we practising?','pizza'),
('A2','I read a book about dolphins.','Interesting.','What was my book about?','dolphins'),
('A2','I read a book about volcanoes.','Interesting.','What was my book about?','volcanoes'),
('B1','My goal is to learn five new words.','We can work on that.','How many words is my goal?','five|5'),
('B1','My goal is to learn ten new words.','We can work on that.','How many words is my goal?','ten|10')]
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def prompt(level,history,user):
    def msg(role,text):
        assert '<|' not in text and '|>' not in text
        return '<|im_start|>'+role+'\n'+text+'<|im_end|>\n'
    p=msg('system','You are Lena, a patient English tutor for CEFR '+level+'. Speak in one or two short English sentences, at most 25 words. Use only provided conversation facts. If missing, ask. Do not correct or diagnose the learner.')
    for role,text in history:p+=msg(role,text)
    return p+msg('user',user)+'<|im_start|>assistant\n<think>\n\n</think>\n\n'
def run(work):
    api=HfApi(token=False);origin=api.model_info('Qwen/Qwen3-0.6B',files_metadata=True)
    assert license_is(origin.card_data.license,'apache-2.0')
    repo='ggml-org/Qwen3-0.6B-GGUF';rev='afe8ad3577aa22500b3cd1c880f153b3b0e1cae8'
    m=api.model_info(repo,revision=rev,files_metadata=True);assert m.sha==rev and not m.private and not m.gated
    names=[s.rfilename for s in m.siblings if s.rfilename.endswith('-Q8_0.gguf')];assert len(names)==1
    path=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(path),n_ctx=1536,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    for mode in ('no_context','heard_context'):
        hit=bounded=questions=0;firsts=[];full=[];sentence=[]
        for level,user,heard,q,want in CASES:
            history=[('user',user),('assistant',heard)] if mode=='heard_context' else []
            llm.reset();t=time.perf_counter();buf='';first=None;first_sentence=None
            for item in llm(prompt(level,history,q),max_tokens=64,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
                token=item['choices'][0]['text'];buf+=token
                if first is None and token.strip():first=time.perf_counter()-t
                if first_sentence is None and re.search(r'[.!?](?:\s|$)',buf):first_sentence=time.perf_counter()-t
            elapsed=time.perf_counter()-t;valid=bool(buf.strip()) and '<think>' not in buf and '</think>' not in buf and '<|' not in buf
            hit+=int(valid and bool(re.search(r'\b(?:'+want+r')\b',buf.lower())))
            bounded+=int(valid and len(buf.split())<=25)
            questions+=int(valid and '?' in buf)
            if first is not None:firsts.append(first*1000)
            if first_sentence is not None and valid:sentence.append(first_sentence*1000)
            full.append(elapsed*1000)
        emit(experiment='lena_context_ablation',mode=mode,fixtures=len(CASES),fact_probe_hits=hit,bounded_responses=bounded,question_responses=questions,p95_first_token_ms=float(np.percentile(firsts,95)) if firsts else None,p95_first_sentence_ms=float(np.percentile(sentence,95)) if sentence else None,p95_full_reply_ms=float(np.percentile(full,95)),model_revision=rev,release_eligible=False,scope='authored lexical probes, no human grading; no audio or learner data; sentence time observed not playback')
    llm.close()
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
