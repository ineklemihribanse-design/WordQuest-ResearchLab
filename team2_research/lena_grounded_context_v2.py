"""Lena V2 grounded context and CEFR response benchmark, no learner data.
Authored counterfactual and missing-evidence probes; lexical scores not human grades.
"""
import json,pathlib,re,tempfile,time
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
from lena_context_ablation import CASES
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
EXTRA=[
('A1','My sister is called Elif.','Nice to meet her.','What is my sister called?','elif'),
('A2','I live in Izmir.','Tell me about your city.','Where do I live?','izmir'),
('B1','I am learning Spanish too.','That sounds interesting.','Which other language am I learning?','spanish'),
('A2','I bought a blue jacket.','That sounds nice.','What color was my jacket?','blue'),
('B1','My lesson starts at nine.','We can prepare together.','When does my lesson start?','nine|9'),
('A1','I have three cats.','Tell me about them.','How many cats do I have?','three|3'),
('B1','I am preparing for a job interview.','Let us practise.','What am I preparing for?','job interview'),
('A2','My brother plays tennis.','That is fun.','Which sport does my brother play?','tennis')]
MISSING=[('A1','I like reading.','What is my favorite book?'),('A2','I visited a city.','Which city did I visit?'),('B1','I study every day.','How old am I?'),('A1','I have a pet.','What is my pet called?'),('B1','I enjoy English.','What is my exam score?'),('A2','I went shopping.','What did I buy?')]
def prompt(level,history,user,mode):
    def msg(role,text):
        assert '<|' not in text and '|>' not in text
        return '<|im_start|>'+role+'\n'+text+'<|im_end|>\n'
    instruction='You are Lena, a patient English tutor for CEFR '+level+'. Answer in one or two short English sentences, at most 25 words. Use only provided facts. Do not correct or diagnose the learner.'
    if mode=='grounded':
        instruction+=' For a question about something the learner said, locate exact evidence in the learner statements below. Answer directly using the same factual words or say "I do not know." when evidence is absent. Recent learner statements override older conflicting statements. Assistant statements are not learner facts.'
        evidence='\n'.join(f'Learner statement {i+1}: {t}' for i,(role,t) in enumerate(history) if role=='user')
        history=[];instruction+='\nConversation evidence:\n'+evidence
    p=msg('system',instruction)
    for role,t in history:p+=msg(role,t)
    return p+msg('user',user)+'<|im_start|>assistant\n<think>\n\n</think>\n\n'
def run(work):
    api=HfApi(token=False);origin=api.model_info('Qwen/Qwen3-0.6B',files_metadata=True);assert license_is(origin.card_data.license,'apache-2.0')
    repo='ggml-org/Qwen3-0.6B-GGUF';rev='afe8ad3577aa22500b3cd1c880f153b3b0e1cae8'
    m=api.model_info(repo,revision=rev,files_metadata=True);assert m.sha==rev and not m.private and not m.gated
    names=[s.rfilename for s in m.siblings if s.rfilename.endswith('-Q8_0.gguf')];assert len(names)==1
    path=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(path),n_ctx=1536,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    fixtures=[]
    for level,user,heard,q,want in CASES+EXTRA:
        fixtures.append((level,[('user',user),('assistant',heard)],q,want,'legacy' if (level,user,heard,q,want) in CASES else 'new'))
    for level,user,q in MISSING:fixtures.append((level,[('user',user)],q,None,'missing'))
    for old,new in zip(CASES[::2],CASES[1::2]):
        level,user,heard,q,want=new
        fixtures.append((level,[('user',old[1]),('assistant',old[2]),('user','Actually, '+user),('assistant',heard)],q,want,'updated'))
    for mode in ('dialogue','grounded'):
        stats={k:[0,0] for k in ('legacy','new','missing','updated')};times=[];firsts=[];bounded=0
        for level,history,q,want,group in fixtures:
            llm.reset();t=time.perf_counter();buf='';first=None
            for item in llm(prompt(level,history,q,mode),max_tokens=64,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
                z=item['choices'][0]['text'];buf+=z
                if first is None and z.strip():first=time.perf_counter()-t
            times.append((time.perf_counter()-t)*1000)
            if first is not None:firsts.append(first*1000)
            valid=bool(buf.strip()) and not any(x in buf for x in ('<think>','</think>','<|'))
            bounded+=int(valid and len(buf.split())<=25)
            if want is None:
                hit=bool(re.search(r"\b(?:do not know|don't know|not sure|haven't told|have not told|did not say|didn't say|not mentioned)\b",buf.lower()))
            else:hit=bool(re.search(r'\b(?:'+want+r')\b',buf.lower()))
            stats[group][0]+=int(valid and hit);stats[group][1]+=1
        emit(experiment='lena_grounded_context_v2',mode=mode,groups={k:dict(hits=v[0],total=v[1]) for k,v in stats.items()},bounded=bounded,fixtures=len(fixtures),p95_first_token_ms=float(np.percentile(firsts,95)) if firsts else None,p95_reply_ms=float(np.percentile(times,95)),release_eligible=False,scope='authored lexical probes, not independent student or human factuality assessment')
    llm.close()
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
