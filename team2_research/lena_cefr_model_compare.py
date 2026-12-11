"""Paired CEFR response probes with pinned real Qwen3 Q8. Research only.
Length, lexical indicators and expected concepts are proxies, not CEFR certification.
"""
import json,pathlib,re,tempfile,time,os
import numpy as np
from huggingface_hub import HfApi
from llama_cpp import Llama,LlamaGrammar
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
TASKS=[
("What does borrow mean?",r"\b(?:take|use|lend|return|give back)\b"),
("What does enormous mean?",r"\b(?:large|big|huge)\b"),
("What does exhausted mean?",r"\b(?:tired|energy)\b"),
("What does purchase mean?",r"\b(?:buy|buying)\b"),
("What does reliable mean?",r"\b(?:trust|depend|count on)\b"),
("What does rarely mean?",r"\b(?:seldom|not often|few|sometimes|uncommon)\b"),
("Give an example of a past event.",r"\b(?:went|played|visited|ate|saw|was|were|had|did|worked|studied)\b"),
("Ask me about my morning.",r"\?"),
("Ask me what food I like.",r"\?"),
("Let us practise ordering food.",r"\b(?:order|food|menu|eat|meal|restaurant|like)\b"),
("Help me practise introducing myself.",r"\b(?:name|introduce|hello|hi|myself|yourself)\b"),
("Ask me about my favorite hobby.",r"\?")
]
LEVELS={"A1":(12,1),"A2":(18,2),"B1":(25,2),"B2":(32,3),"C1":(40,3),"C2":(45,3)}
def prompt(level,q,mode):
    words,sentences=LEVELS[level]
    system=f"You are Lena, a friendly English tutor. The student is CEFR {level}. Answer the question in English. Do not assess or correct their grammar or pronunciation."
    if mode in ("level_policy","guided"):
        system+=f" Use at most {words} words and {sentences} sentences. "
        system+= {"A1":"Use familiar everyday words and one simple idea. Give concrete examples. Avoid idioms.","A2":"Use short everyday sentences with simple examples.","B1":"Explain clearly with a short example if useful.","B2":"Allow richer vocabulary and precise explanation but remain concise.","C1":"Use precise idiomatic English and clarify subtle distinctions.","C2":"Use nuanced natural English and clear distinctions without unnecessary complexity."}[level]
    if mode=="guided":
        system+=" Start with a direct answer. For meaning, explain the meaning rather than repeating the word. For practice, ask the requested question directly. Example: What does tiny mean? It means very small. Example: Ask about my weekend. What did you do last weekend?"
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def run(work):
    api=HfApi(token=False)
    size=os.environ.get("LENA_SIZE","0.6B");assert size in ("0.6B","1.7B")
    origin=api.model_info("Qwen/Qwen3-"+size,files_metadata=True)
    assert license_is(origin.card_data.license,"apache-2.0") and not origin.private and not origin.gated
    repo="ggml-org/Qwen3-"+size+"-GGUF"
    rev="afe8ad3577aa22500b3cd1c880f153b3b0e1cae8" if size=="0.6B" else api.model_info(repo,files_metadata=True).sha
    assert re.fullmatch(r"[0-9a-f]{40}",rev)
    m=api.model_info(repo,revision=rev,files_metadata=True)
    assert m.sha==rev and not m.private and not m.gated
    quant="-Q8_0.gguf" if size=="0.6B" else "-Q4_K_M.gguf"
    names=[s.rfilename for s in m.siblings if s.rfilename.lower().endswith(quant.lower())];assert len(names)==1
    p=verify_file(api,repo,m,names[0],work,"model")
    print(json.dumps(dict(event="teacher_model",repo=repo,revision=rev,origin_revision=origin.sha,quantization=quant,bytes=p.stat().st_size)),flush=True)
    llm=Llama(model_path=str(p),n_ctx=1536,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    grammar=LlamaGrammar.from_string('root ::= [A-Za-z] tail{0,239}\ntail ::= [A-Za-z0-9 .,!?;:()] | "-" | "\x27"',verbose=False)
    for mode in ("level_policy","guided"):
        for level,(limit,slimit) in LEVELS.items():
            lens=[];sent=[];lat=[];concept=budget=valid_count=0
            for q,expected in TASKS:
                llm.reset();t=time.perf_counter()
                result=llm(prompt(level,q,mode),max_tokens=96,temperature=0,stop=["<|im_end|>","<|endoftext|>"],**({"grammar":grammar} if mode=="guided" else {}))
                response=result["choices"][0]["text"].strip()
                lat.append((time.perf_counter()-t)*1000)
                valid=bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 .,!?;:\x27()\-]{0,239}",response))
                words=re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?",response)
                n=len(words);ns=max(1,len(re.findall(r"[.!?]+(?:\s|$)",response))) if valid else 0
                lens.append(n);sent.append(ns)
                valid_count+=int(valid);concept+=int(valid and bool(re.search(expected,response,re.I)))
                budget+=int(valid and 0<n<=limit and 0<ns<=slimit)
            print(json.dumps(dict(experiment="lena_cefr_model_compare",model=size,revision=rev,mode=mode,level=level,fixtures=len(TASKS),valid=valid_count,concept_hits=concept,budget_hits=budget,median_words=float(np.median(lens)),median_sentences=float(np.median(sent)),p95_ms=float(np.percentile(lat,95)),release_eligible=False,scope="Authored lexical and length proxies; no teacher grading or real learner evidence")),flush=True)
    llm.close()
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
