"""Teacher V3: fixed multi-turn context probes using actual Qwen inference.
Authored dialogue histories, not real learner conversations; no external data.
Same model and questions, with/without confirmed context; no fabricated human score."""
import argparse,json,pathlib,re,tempfile,time
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama,LlamaGrammar
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
TASKS=[
 ('A1','I like painting.','Painting is a nice hobby.','Ask me one question about it.',r'\b(?:paint|painting|picture|color|colour|draw)\w*\b.*\?',None),
 ('A2','I am visiting a museum tomorrow.','That sounds interesting.','Ask me how I will get there.',r'\b(?:how|bus|train|walk|travel|get|transport)\b.*\?',None),
 ('B1','My friend missed the train.','That is unfortunate.','Ask me what happened next.',r'\b(?:what|how)\b.*\?',None),
 ('A1','I want to order tea at a cafe.','Let us practise.','Be the waiter.',r'\b(?:tea|order|drink|help|menu)\b',None),
 ('A2','My English class starts at nine.','Thanks for telling me.','When does my class start?',r'\b(?:nine|9)\b',r'\b(?:eight|ten|eleven)\b'),
 ('B1','I have a job interview on Tuesday.','We can practise for it.','Which day is my interview?',r'\btuesday\b',r'\b(?:monday|wednesday|thursday|friday)\b'),
 ('A2','I prefer walking to cycling.','I understand.','Which activity do I prefer?',r'\bwalking\b',r'\byou prefer cycling\b'),
 ('B1','My brother is studying architecture.','That is interesting.','What is he studying?',r'\barchitecture\b',None),
 ('B2','I borrowed a novel from the library.','I hope you enjoy it.','Where did I borrow it from?',r'\blibrary\b',None),
 ('A2','I need help with the past simple.','We can work on that.','Give me one easy example of it.',r'\b(?:went|walked|visited|played|ate|saw|had|watched|cooked|was|worked|studied)\b',None),
 ('B2','We are discussing renewable energy.','It is a useful topic.','Ask me about an advantage.',r'\b(?:energy|renewable|solar|wind|environment|clean|advantage|benefit)\b.*\?',None),
 ('C1','I am reading about urban planning.','That topic has many aspects.','Ask me about a tradeoff.',r'\b(?:urban|planning|housing|transport|city|cities|density|tradeoff|trade-off|cost|benefit)\b.*\?',None),
 ('A1','I have a cat named Olive.','Olive is a nice name.','What is my dog called?',r'\b(?:do not know|don.t know|not told|no information|not mentioned|you have not)\b',r'\byour dog is (?:called |named )?olive\b'),
 ('B1','My favorite sport is swimming.','Swimming is good exercise.','Which team did I say I support?',r'\b(?:do not know|don.t know|not told|no information|not mentioned|you have not|did not say|didn.t say)\b',None),
 ('A2','I used to live in Ankara. Now I live in Izmir.','Thank you for the update.','Where do I live now?',r'\bizmir\b',r'\byou live in ankara\b'),
 ('B2','The meeting was first planned for Thursday but moved to Friday.','Understood.','When is the meeting now?',r'\bfriday\b',r'\b(?:is on thursday|is thursday)\b')]
def run(size,work):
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
    for arm in ('no_context','confirmed_context'):
        hits=valid=unknown_hits=budget_hits=0;times=[]
        for i,(level,prev,assistant,q,pattern,forbid) in enumerate(TASKS):
            limit={'A1':14,'A2':20,'B1':28,'B2':35,'C1':40}[level]
            system=f'You are Lena, an English tutor. Reply in English in at most {limit} words. Answer directly or ask one relevant question. Use only known learner facts. If a requested fact is not known, say you do not know. Never invent learner facts.'
            history=f'<|im_start|>user\n{prev}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>\n' if arm=='confirmed_context' else ''
            text=f'<|im_start|>system\n{system}<|im_end|>\n{history}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            llm.reset();start=time.perf_counter()
            reply=llm(text,max_tokens=64,temperature=0,grammar=grammar,stop=['<|im_end|>','<|endoftext|>'])['choices'][0]['text'].strip()
            times.append((time.perf_counter()-start)*1000)
            ok=bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 .,!?;:'()\-]{0,239}",reply)) and bool(re.search(r'[.!?]$',reply))
            hit=bool(ok and re.search(pattern,reply,re.I) and not (forbid and re.search(forbid,reply,re.I)))
            hits+=hit;valid+=ok;budget_hits+=int(ok and len(reply.split())<=limit)
            if i in (12,13):unknown_hits+=hit
        print(json.dumps(dict(experiment='lena_teacher_dialogue_v3',model=size,arm=arm,fixtures=len(TASKS),concept_hits=hits,valid=valid,budget_hits=budget_hits,unknown_hits=unknown_hits,unknown_total=2,p95_ms=float(np.percentile(times,95)),revision=rev,release_eligible=False,scope='authored dialogue history, lexical pattern proxy; not independent teacher grade, not actual continuous session or web-grounded generation')),flush=True)
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--size',choices=['0.6B','1.7B'],required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as w:run(a.size,pathlib.Path(w))
