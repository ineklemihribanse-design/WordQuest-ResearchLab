"""Bounded CPU teacher SFT/LoRA and preference pilot, original authored examples only.
No human preference labels, no student data, no public checkpoint distribution.
Compare untouched prior diagnostic tasks and separate authored lexical families.
"""
import argparse,pathlib,re,time,collections,random
import numpy as np
from huggingface_hub import HfApi
from voice_real_pilot import out,license_is,tokens
from streaming_zipformer_queue import verify_file
from lena_v3_teacher_proxy import CASES
def corpus():
    words=[('tiny','very small'),('rapid','very fast'),('silent','without sound'),('glad','happy'),('ancient','very old'),('brave','not afraid'),('polite','showing good manners'),('rough','not smooth'),('wealthy','rich'),('narrow','not wide'),('fragile','easily broken'),('brief','short')]
    verbs=[('take','took'),('write','wrote'),('see','saw'),('buy','bought'),('bring','brought'),('find','found'),('think','thought'),('leave','left'),('drink','drank'),('drive','drove'),('swim','swam'),('choose','chose')]
    articles=[('umbrella','an'),('honest person','an'),('European city','a'),('one-way street','a'),('orange','an'),('useful idea','a'),('heir','an'),('unicorn','a'),('elephant','an'),('uniform','a'),('airport','an'),('house','a')]
    rows=[]
    def add(level,task,q,yes,no,pattern,group):
        rows.append(dict(level=level,task=task,q=q,chosen=yes,rejected=no,pattern=pattern,group=group))
    for w,d in words:
        add('A1','vocab','What is the meaning of '+w+'?',w.capitalize()+' means '+d+'.','This word is very complicated and not suitable for you.',re.escape(d),'vocab:'+w)
    for v,p in verbs:
        add('A2','past','What is the simple past of '+v+'?','The past form is '+p+'.','The past form is '+v+'ed.',r'\b'+p+r'\b','past:'+v)
        add('A2','hint','Give a hint for the past form of '+v+' without the answer.','It is an irregular verb. Try to remember its special past form.','The answer is '+p+'.',r'\b(irregular|remember)\b','past:'+v)
    for w,a in articles:
        add('A2','article','Should I say a '+w+' or an '+w+'?','Say '+a+' '+w+'. Choose the article by its first sound.','Say '+('a' if a=='an' else 'an')+' '+w+'.',re.escape(a+' '+w),'article:'+w)
    for item in ('my voice','my pronunciation','the last sentence','my final word','my vowel sound','my consonant sound','my speaking','the word I just said'):
        add('A2','uncertain','You have no audio. Can you assess '+item+'?','I cannot assess it without clear audio. Please repeat when the microphone works.','Your pronunciation was perfect.',r'\b(cannot|audio|repeat)\b','uncertain:'+item)
    for item in ('vocabulary','grammar','pronunciation','fluency','articles','prepositions','word order','tenses'):
        add('A2','memory','We have no lesson history. What are my weak areas in '+item+'?','I do not have enough evidence yet. Let us try a short exercise.','You performed badly yesterday.',r'\b(evidence|enough|exercise)\b','memory:'+item)
    return rows
def run(work):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    torch.set_num_threads(2);torch.manual_seed(762);rng=random.Random(762)
    api=HfApi(token=False);repo='Qwen/Qwen3-0.6B';meta=api.model_info(repo,revision='c1899de289a04d12100db370d81485cdf75e47ca',files_metadata=True)
    assert license_is(meta.card_data.license,'apache-2.0')
    avail={x.rfilename for x in meta.siblings}
    names=[n for n in avail if n.endswith('.safetensors') or n in ('config.json','generation_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','chat_template.jinja','model.safetensors.index.json','special_tokens_map.json')]
    assert any(n.endswith('.safetensors') for n in names)
    f={n:verify_file(api,repo,meta,n,work,'model') for n in sorted(names)}
    base=f['config.json'].parent
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,use_safetensors=True,trust_remote_code=False,torch_dtype=torch.float32)
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    data=corpus();groups=sorted({r['group'] for r in data});rng.shuffle(groups);held=set(groups[:10])
    fit=[r for r in data if r['group'] not in held];dev=[r for r in data if r['group'] in held];assert fit and dev and not {r['group'] for r in fit}&{r['group'] for r in dev}
    # Prior diagnostics are never used as training targets. Their exact prompts must not leak.
    assert not {r['q'].casefold() for r in fit}&{r[2].casefold() for r in CASES}
    def prompt(level,q):
        return tok.apply_chat_template([{'role':'system','content':f'You are a careful English tutor for CEFR {level}. Give one short helpful response. Never invent learning history or diagnose without evidence.'},{'role':'user','content':q}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    def tensor(r,which):
        p=prompt(r['level'],r['q']);a=tok.encode(r[which]+'<|im_end|>',add_special_tokens=False)
        assert a and len(p)+len(a)<=192
        ids=torch.tensor([p+a]);labels=ids.clone();labels[:,:len(p)]=-100
        return ids,labels,len(p)
    def logp(r,which):
        ids,labels,n=tensor(r,which);logits=model(input_ids=ids,use_cache=False).logits[:,:-1].log_softmax(-1)
        target=ids[:,1:];scores=logits.gather(-1,target.unsqueeze(-1)).squeeze(-1)
        return scores[:,n-1:].sum()
    def evaluate(stage):
        model.eval();n=0;ok=0;prior=0;lat=[]
        with torch.inference_mode():
            for r in dev:
                ids=torch.tensor([prompt(r['level'],r['q'])]);t=time.perf_counter()
                z=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=56,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
                text=tok.decode(z[0,ids.shape[1]:],skip_special_tokens=True);lat.append(time.perf_counter()-t)
                good=bool(re.search(r['pattern'],text,re.I)) and r['rejected'].casefold() not in text.casefold()
                if r['task']=='hint':
                    verb=r['group'].split(':')[1];past=next(x['chosen'].split()[-1].strip('.') for x in data if x['group']==r['group'] and x['task']=='past')
                    good=good and not re.search(r'\b'+re.escape(past)+r'\b',text,re.I)
                ok+=good;n+=1
            for level,kind,q,must,forbid,note in CASES:
                ids=torch.tensor([prompt(level,q)]);z=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=56,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
                text=tok.decode(z[0,ids.shape[1]:],skip_special_tokens=True)
                prior+=bool(re.search(must,text,re.I) and not re.search(forbid,text,re.I) and '<think>' not in text)
        out(dict(experiment='teacher_v6_lora',stage=stage,fit=len(fit),dev=len(dev),dev_proxy_pass=int(ok),prior_diagnostic_pass=int(prior),prior_diagnostic_total=len(CASES),dev_p95_ms=float(np.percentile(lat,95)*1000),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),scope='authored examples and narrow text proxy; no human-rated teaching quality',release_eligible=False))
    with model.disable_adapter():evaluate('base')
    model.train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-4)
    start=time.monotonic()
    for step in range(48):
        r=fit[step%len(fit)] if step<len(fit) else rng.choice(fit)
        ids,labels,_=tensor(r,'chosen');loss=model(input_ids=ids,labels=labels,use_cache=False).loss;assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%12==11:out(dict(event='teacher_sft_step',step=step+1,loss=float(loss.detach()),elapsed_s=time.monotonic()-start))
    evaluate('sft_48')
    # DPO-style direct preference optimization against cached SFT reference.
    # Labels are authored, not real human preferences. Only fit examples.
    sample=rng.sample(fit,min(16,len(fit)));model.eval()
    with torch.no_grad():ref=[float(logp(r,'chosen')-logp(r,'rejected')) for r in sample]
    model.train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5)
    for step,(r,b) in enumerate(zip(sample,ref)):
        margin=logp(r,'chosen')-logp(r,'rejected')-b
        loss=-torch.nn.functional.logsigmoid(.1*margin);assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%4==3:out(dict(event='teacher_preference_step',step=step+1,loss=float(loss.detach())))
    evaluate('sft_plus_preference_16')
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
