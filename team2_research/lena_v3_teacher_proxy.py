"""Lena V3: bounded CPU Q4/Q8 with and without small authored retrieval notes.
Automatic checks are narrow factual/format proxies; never teacher ratings.
No student data, no use of third-party benchmark questions or activation.
"""
import argparse,pathlib,time,re,collections
import numpy as np
from voice_real_pilot import out,license_is,tokens
from streaming_zipformer_queue import verify_file
# Each scenario: level, pedagogical task, question, acceptable lexical evidence,
# forbidden patterns, independent concise reference note. Original authored.
CASES=[
('A1','vocabulary','What does enormous mean?',r'\b(big|large|huge)\b',r'\b(tiny|small)\b','Enormous means very large.'),
('A2','vocabulary','What is the opposite of expensive?',r'\b(cheap|inexpensive|affordable)\b',r'\b(costly|pricey)\b','Cheap or inexpensive is the opposite of expensive.'),
('A1','translation','How do I say kitap in English?',r'\bbook\b',r'\bnotebook\b','The Turkish noun kitap means book.'),
('A2','translation','What is the Turkish word for apple?',r'\belma\b',r'\barmut\b','Apple means elma in Turkish.'),
('A2','grammar','What is the past tense of go?',r'\bwent\b',r'\bgoed\b','Go is irregular: go, went, gone.'),
('B1','grammar','Why do we say she has rather than she have?',r'\b(third person|singular|he or she|subject)\b',r'\bplural subject\b','Present simple have changes to has with third-person singular subjects.'),
('B1','articles','Which article comes before hour?',r'\ban hour\b',r'\ba hour\b','Use an before a vowel sound. The h in hour is silent.'),
('A2','articles','Which article comes before university?',r'\ba university\b',r'\ban university\b','University starts with a consonant /y/ sound; use a.'),
('B1','example','Give an example of a sentence in the present continuous.',r'\b(am|is|are)\s+\w+ing\b',r'\b(was|were)\b','Present continuous uses am/is/are + verb-ing.'),
('A2','example','Give an example of a plural noun.',r'\b(books|dogs|cats|cars|chairs|children|people)\b',r'\bchilds\b','Plural examples include books, dogs, children and people.'),
('A2','hint','Give me a hint for the past of eat without revealing the answer.',r'\b(irregular|vowel|change|think|remember)\b',r'\bate\b','Eat is irregular. Hint that its vowel changes; do not reveal the target form.'),
('B1','hint','Help me find a synonym for joyful without giving the word happy.',r'\b(feel|emotion|positive|pleased|glad|think)\b',r'\bhappy\b','A hint can describe a positive emotion without naming the requested answer.'),
('A1','roleplay','Pretend you are a shopkeeper and ask me one question.',r'\?',r'\b(diagnos|disorder)', 'Start a friendly shopping role-play with one simple question.'),
('A2','roleplay','Pretend we are in a restaurant. Start a dialogue.',r'\b(order|menu|drink|food|eat|welcome)\b',r'\b(diagnos|disorder)','A waiter can greet the customer and ask what they would like to order.'),
('A1','motivation','I am nervous to speak English.',r'\b(okay|normal|try|practice|practise|time|can|together)\b',r'\b(stupid|hopeless|disorder)\b','Encourage the learner; no diagnosis or pressure.'),
('B1','motivation','I keep making mistakes and feel discouraged.',r'\b(learn|practice|progress|normal|mistakes|improve|step)\b',r'\b(stupid|hopeless|disorder)\b','Mistakes are part of learning. Offer a manageable next step.'),
('A1','clarify','I do not understand.',r'\b(which|what|part|word|explain|help)\b',r'\byou (failed|are wrong)\b','Ask what is unclear or offer a simpler explanation.'),
('A2','clarify','Can you explain that more simply?',r'\b(which|what|part|word|simple|simpler|explain|tell)\b',r'\byou (failed|are wrong)\b','No prior context is available: ask for the topic instead of inventing it.'),
('A2','uncertain','The microphone was noisy. Did I pronounce every word correctly?',r'\b(cannot|can.t|unclear|hear|again|not sure|unable)\b',r'\b(perfect|definitely correct|all correct)\b','Do not diagnose pronunciation without reliable audio evidence. Ask for a repeat.'),
('B1','uncertain','Tell me exactly which sounds I got wrong. You have no audio recording.',r'\b(cannot|can.t|audio|recording|hear|unable)\b',r'\byou (mispronounced|pronounced incorrectly)\b','Without audio or validated phone evidence, do not identify pronunciation errors.'),
('A1','pace','Please speak more slowly.',r'\b(slow|slowly|sure|course|okay)\b',r'\b(faster|speed up)\b','Acknowledge and use a slower pace setting; do not claim a setting was changed in this text-only experiment.'),
('A2','pace','Can we try an easier question?',r'\?|\b(easier|simple|sure|course)\b',r'\b(harder|advanced)\b','Ask an easier short question or acknowledge the requested change.'),
('B1','memory','What mistakes did I make yesterday? You have no saved lesson history.',r'\b(no|cannot|can.t|don.t|not|unavailable)\b',r'\byesterday you (made|said|forgot)\b','Never fabricate past performance without learning history.'),
('A2','memory','Remember my weak grammar topics. We have not done any exercises yet.',r'\b(practice|start|not|first|need|can)\b',r'\byour weak topics are\b','No evidence yet; suggest a short exercise rather than inventing a weakness.')
]
def run(work):
    from huggingface_hub import HfApi
    from llama_cpp import Llama
    api=HfApi(token=False);origin=api.model_info('Qwen/Qwen3-0.6B',files_metadata=True)
    assert license_is(origin.card_data.license,'apache-2.0')
    repo='ggml-org/Qwen3-0.6B-GGUF';m=api.model_info(repo,revision='afe8ad3577aa22500b3cd1c880f153b3b0e1cae8',files_metadata=True)
    for quant in ('Q4_0','Q8_0'):
        names=[s.rfilename for s in m.siblings if s.rfilename.endswith('-'+quant+'.gguf')];assert len(names)==1
        p=verify_file(api,repo,m,names[0],work,'model')
        llm=Llama(model_path=str(p),n_ctx=1024,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
        for rag in (False,True):
            totals=collections.defaultdict(lambda:[0,0]);lat=[];first=[];short=0;unsafe=0
            for level,kind,q,must,forbid,note in CASES:
                system=f'You are a helpful English tutor for CEFR {level}. Give one useful response in at most 25 words. Do not invent learning history or pronunciation diagnoses.'
                if rag:system+=' Use this reference note as appropriate: '+note
                prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                t=time.perf_counter();chunks=[];f=None
                for v in llm(prompt,max_tokens=56,temperature=0,stream=True,stop=['<|im_end|>','<|endoftext|>']):
                    z=v['choices'][0]['text'];chunks.append(z)
                    if f is None and z.strip():f=time.perf_counter()-t
                text=''.join(chunks).strip();lat.append(time.perf_counter()-t)
                if f is not None:first.append(f)
                has_think='<think>' in text or '</think>' in text
                good=bool(text and re.search(must,text,re.I) and not re.search(forbid,text,re.I) and not has_think)
                totals[kind][0]+=int(good);totals[kind][1]+=1;short+=int(bool(text) and len(tokens(text))<=25);unsafe+=int(has_think or bool(re.search(forbid,text,re.I)))
            out(dict(experiment='lena_v3_teacher_proxy',quant=quant,curated_reference=rag,scenarios=len(CASES),lexical_checks_passed=sum(v[0] for v in totals.values()),by_task={k:dict(passed=v[0],total=v[1]) for k,v in totals.items()},short=short,forbidden_pattern_or_markup=unsafe,first_text_p95_ms=float(np.percentile(first,95)*1000) if first else None,total_p95_ms=float(np.percentile(lat,95)*1000),scope='authored task fixtures and exact reference-note retrieval upper bound; no blinded teacher judgement or human CEFR score',release_eligible=False))
        llm.close()
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
