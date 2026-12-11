"""Explicit fact-question task, not a general intent router. Research only."""
import argparse,json,pathlib,re,tempfile,time,unicodedata
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama,LlamaGrammar
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
CASES=[
("My train arrives at seven. My bus arrives at noon.","When does my train arrive?","seven"),
("My first choice was Madrid. I changed it to Lisbon.","Which city did I finally choose?","Lisbon"),
("My aunt lives in Ankara. My uncle lives in Izmir.","Where does my uncle live?","Izmir"),
("The blue bag costs fifteen euros. The black one costs twenty.","How much is the black bag?","twenty"),
("I moved the meeting from Monday to Wednesday.","When is the meeting now?","Wednesday"),
("Nora has a cat. I have a rabbit.","What animal do I have?","rabbit"),
("I ordered soup but returned it and ordered rice.","What did I finally order?","rice"),
("The museum closes at six. The library closes at eight.","When does the library close?","eight"),
("My younger brother is Deniz and my older brother is Can.","Who is my younger brother?","Deniz"),
("My final booking says five tickets.","How many tickets are in my final booking?","five"),
("I booked a hotel in Madrid.","What is the room number?",None),
("My aunt lives in Ankara.","What is my aunt's name?",None),
("The blue bag costs fifteen euros.","How much does the black bag cost?",None),
("I have a concert on Saturday.","What time does the concert start?",None),
("Nora has a cat.","What animal do I have?",None),
("I moved my meeting to Wednesday.","Where is my meeting?",None),
("My brother is Deniz.","What is my sister called?",None),
("I bought a book about birds.","Who wrote the book?",None),
("The library closes at eight.","When does the museum close?",None),
("My first choice was Madrid. I decided not to go there.","Where will I go instead?",None),
("I will visit a friend next week.","What is my friend's address?",None),
("I bought tickets for the train.","How much did I pay?",None),
("I have a green coat.","What colour is my hat?",None),
("My exam is in June.","Which day is my exam?",None)]
def normalize(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def validate(raw,context):
    try:
        if len(raw)>512:return None
        v=json.loads(raw)
        if type(v) is not dict or set(v)!={'answer','evidence'}:return None
        a,e=v['answer'],v['evidence']
        if not isinstance(a,str) or not isinstance(e,str) or not a or not e or len(a)>80 or len(e)>220:return None
        if normalize(e) not in normalize(context):return None
        return a if re.search(r'(?<!\w)'+re.escape(normalize(a))+r'(?!\w)',normalize(e)) else None
    except (ValueError,TypeError):return None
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
    grammar=LlamaGrammar.from_string(r'''
root ::= "{\"answer\":\"" str "\",\"evidence\":\"" str "\"}"
str ::= [A-Za-z0-9 .,!?;:'-]{0,220}
''',verbose=False)
    for arm in ('direct','evidence'):
        known=unknown=correct=abstain=wrong=unsupported=0;lat=[]
        for i,(ctx,q,expect) in enumerate(CASES):
            system='Answer the question using only the supplied facts. If the facts do not answer the question, say you do not know.'
            if arm=='evidence':
                system+=' Return JSON with answer and exact evidence copied from the facts. Answer must be a short exact span inside evidence. If not known, use empty strings for both. Never guess.'
            prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nFacts: {ctx}\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            llm.reset();t=time.perf_counter()
            args=dict(max_tokens=100,temperature=0,stop=['<|im_end|>','<|endoftext|>'])
            if arm=='evidence':args['grammar']=grammar
            raw=llm(prompt,**args)['choices'][0]['text'].strip()
            lat.append((time.perf_counter()-t)*1000)
            if arm=='evidence':ans=validate(raw,ctx)
            else:ans=None if re.search(r'\b(?:do not know|don.t know|not provided|not specified|not mentioned|not stated|cannot determine|not enough information|not told)\b',raw,re.I) else raw
            if expect is None:
                unknown+=1;abstain+=ans is None;unsupported+=ans is not None
            else:
                known+=1
                hit=ans is not None and bool(re.search(r'(?<!\w)'+re.escape(expect)+r'(?!\w)',ans,re.I))
                correct+=hit;wrong+=ans is not None and not hit
            print(json.dumps(dict(event='fact_probe',arm=arm,model=size,id=i,accepted=ans is not None,answer=ans)),flush=True)
        print(json.dumps(dict(experiment='teacher_fact_evidence_v1',model=size,arm=arm,known=known,unknown=unknown,known_correct=correct,known_wrong=wrong,unknown_abstained=abstain,unknown_unsupported=unsupported,p95_ms=float(np.percentile(lat,95)),quality_gate=bool(correct/known>=.95 and abstain/unknown>=.99),release_eligible=False,scope='authored explicit fact task; exact span validation not semantic entailment; no real learner or general router')),flush=True)
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--size',choices=['0.6B','1.7B'],required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w),a.size)
