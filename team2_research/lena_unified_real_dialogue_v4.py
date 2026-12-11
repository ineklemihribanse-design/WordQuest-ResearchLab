"""Actual Qwen model in the unified V4 session. Compare acknowledged and
unacknowledged turns on authored new two-turn examples. No physical audio."""
import json,pathlib,re,tempfile,time,os,uuid
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama,LlamaGrammar
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
from lena_unified_secure_v4 import Session
from lena_recall_secure_v1 import SecureRecall
PROBES=[
 ('A2','I bought a yellow umbrella.','What color is my umbrella?',r'\byellow\b'),
 ('B1','My sister works in a bakery.','Where does my sister work?',r'\bbakery\b'),
 ('A2','I have a piano lesson on Monday.','Which day is my lesson?',r'\bmonday\b'),
 ('B1','The bus ticket costs eight euros.','How much does the ticket cost?',r'\b(?:eight|8)\b'),
 ('A2','I planted tomatoes in my garden.','What did I plant?',r'\btomatoes\b'),
 ('B2','I am reading about coral reefs.','Ask me a question about this subject.',r'\b(?:coral|reef|ocean|marine)\w*\b.*\?'),
 ('B1','I changed my booking from June to July.','Which month is my booking for?',r'\bjuly\b'),
 ('A1','I have a blue bicycle.','What color is my bicycle?',r'\bblue\b')]
def run(work):
    size='0.6B'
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
    def generate(level,text,history):
        limit={'A1':14,'A2':20,'B1':28,'B2':35,'C1':40,'C2':40,'YDS':40}[level]
        system=f'You are Lena, an English tutor. Reply in English in at most {limit} words. Use only known learner facts. If information is missing, say you do not know. Do not invent facts.'
        def safe(s):
            return s.replace('<',' ').replace('>',' ').replace('\n',' ')[:300]
        hist=''.join(f'<|im_start|>user\n{safe(u)}<|im_end|>\n<|im_start|>assistant\n{safe(v)}<|im_end|>\n' for u,v in history)
        prompt=f'<|im_start|>system\n{system}<|im_end|>\n{hist}<|im_start|>user\n{safe(text)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        llm.reset()
        return llm(prompt,max_tokens=64,temperature=0,grammar=grammar,stop=['<|im_end|>','<|endoftext|>'])['choices'][0]['text'].strip()
    for arm in ('unacknowledged','acknowledged'):
        hits=valid=first_valid=0;times=[];history_counts=[]
        for level,first,second,pattern in PROBES:
            p=str(uuid.uuid4());db=SecureRecall(work/(p+'.sqlite'),p,os.urandom(32))
            session=Session(p,db,generate)
            try:
                start=session.respond(first,level=level,final=True,confirmed=True)
                if start.get('route')=='local_dialogue':
                    first_valid+=1
                    if arm=='acknowledged':assert session.acknowledge(start['turn'],heard=True)
                history_counts.append(len(session.history))
                t=time.perf_counter()
                out=session.respond(second,level=level,final=True,confirmed=True)
                times.append((time.perf_counter()-t)*1000)
                reply=out.get('reply','')
                ok=out.get('route')=='local_dialogue' and bool(re.search(r'[.!?]$',reply))
                valid+=ok;hits+=bool(ok and re.search(pattern,reply,re.I))
            finally:session.close()
        print(json.dumps(dict(experiment='lena_unified_real_dialogue_v4',arm=arm,fixtures=len(PROBES),first_valid=first_valid,valid=valid,concept_hits=hits,history_pairs=sum(history_counts),p95_ms=float(np.percentile(times,95)),release_eligible=False,scope='actual Qwen CPU inference through unified session; authored two-turn lexical probes; mock acknowledgement, not device playback or independent teaching grade')),flush=True)
    llm.close()
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
