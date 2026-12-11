"""Native tiny model Reflex and Judge pilot. Fixed authored held-out text.
No tool execution: classify requested action and accept/reject grammar edits.
"""
import argparse,json,time,tempfile,resource
import numpy as np
from nextgen_candidate_admission import CATALOG,prepare_native,emit
from lena_teacher_seed_router import INTENTS,OOS
# Independent authored binary minimal pairs; split by grammar family.
JUDGE={
'cal':[
('She go to school.','She goes to school.',True),('She goes to school.','She go to school.',False),
('He have a dog.','He has a dog.',True),('He has a dog.','He has a cat.',False),
('I saw a elephant.','I saw an elephant.',True),('I saw an elephant.','I saw the elephant.',False),
('They is ready.','They are ready.',True),('They are ready.','They were ready.',False),
('We was happy.','We were happy.',True),('We were happy.','We are happy.',False),
('I am reading a book.','I read a book.',False),('She does not like coffee.','She likes coffee.',False)],
'dev':[
('Yesterday he walk home.','Yesterday he walked home.',True),('Yesterday he walked home.','Yesterday he ran home.',False),
('I have lived here since three years.','I have lived here for three years.',True),('I have lived here for three years.','I have lived here for two years.',False),
('If I will see her, I will call.','If I see her, I will call.',True),('If I see her, I will call.','If I see him, I will call.',False),
('He is taller then me.','He is taller than me.',True),('He is taller than me.','He is shorter than me.',False),
('She is interested on music.','She is interested in music.',True),('She is interested in music.','She is interested in art.',False),
('I do not know where is he.','I do not know where he is.',True),('I do not know where he is.','I know where he is.',False)]}
def run(key):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(2);torch.manual_seed(762)
    with tempfile.TemporaryDirectory() as w:
        folder,m=prepare_native(CATALOG[key],w)
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
        net=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32).eval()
        def classify(prompt,labels):
            # Candidate-only next-token/sequence likelihood; no generated actions.
            if tok.chat_template:prefix=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
            else:prefix=prompt+'\nAnswer:'
            ids=tok(prefix,return_tensors='pt',add_special_tokens=False).input_ids
            scores=[]
            with torch.inference_mode():
                for label in labels:
                    tail=tok(' '+label,add_special_tokens=False,return_tensors='pt').input_ids
                    assert tail.shape[1]>0
                    x=torch.cat([ids,tail],dim=1)
                    z=net(x,use_cache=False).logits[:,ids.shape[1]-1:-1,:]
                    lp=z.log_softmax(-1).gather(-1,tail.unsqueeze(-1)).squeeze(-1).mean()
                    scores.append(float(lp))
            z=np.asarray(scores);p=np.exp(z-z.max());p/=p.sum()
            return int(p.argmax()),float(p.max()),float(np.sort(p)[-1]-np.sort(p)[-2])
        intents=list(INTENTS)+['unknown']
        labels=list('ABCDEFGHIJK')
        assert len(labels)==len(intents)
        descriptions='; '.join(f'{a}={b}' for a,b in zip(labels,intents))
        def reflex(split):
            idx=1 if split=='cal' else 2
            rows=[(x,k) for k,v in INTENTS.items() for x in v[idx]]+[(x,'unknown') for x in OOS[split]]
            out=[];ts=[]
            for q,k in rows:
                t=time.perf_counter();i,p,margin=classify('Choose the single learner intent. '+descriptions+'. Learner: '+q+'. Answer only the option letter.',labels);ts.append((time.perf_counter()-t)*1000);out.append((k,intents[i],p,margin))
            return out,ts
        def rm(rows,t):
            ok=[r for r in rows if r[1]!='unknown' and r[2]>=t]
            known=sum(r[0]!='unknown' for r in rows);unknown=len(rows)-known
            return dict(coverage=sum(r[0]!='unknown' for r in ok)/known,precision=sum(r[0]==r[1] for r in ok)/max(1,len(ok)),unknown_recall=1-sum(r[0]=='unknown' for r in ok)/unknown,accepted=len(ok))
        c,ct=reflex('cal');d,dt=reflex('dev')
        gates=[(float(t),rm(c,t)) for t in np.linspace(.1,1,91)];passed=[a for a in gates if a[1]['precision']>=.95 and a[1]['coverage']>=.5 and a[1]['unknown_recall']>=.9]
        t,cr=max(passed,key=lambda a:a[1]['coverage']) if passed else (1.01,rm(c,1.01))
        dr=rm(d,t)
        emit(experiment='nextgen_reflex_native',model=key,revision=m.sha,threshold=t,cal=cr,dev=dr,p95_ms=float(np.percentile(dt,95)),closed_accuracy=sum(a==b for a,b,_,_ in d)/len(d),gate=bool(passed and dr['precision']>=.95 and dr['coverage']>=.5 and dr['unknown_recall']>=.9),release_eligible=False)
        def judge(split):
            results=[];times=[]
            for a,b,y in JUDGE[split]:
                t=time.perf_counter();i,p,_=classify('Original: '+a+'\nProposed correction: '+b+'\nIs the correction necessary, grammatically correct and meaning preserving? A=yes B=no. Answer only A or B.',['A','B']);times.append((time.perf_counter()-t)*1000);results.append((y,p if i==0 else 1-p))
            return results,times
        def jm(rows,t):
            tp=sum(y and p>=t for y,p in rows);fp=sum(not y and p>=t for y,p in rows);pos=sum(y for y,p in rows)
            return dict(tp=tp,fp=fp,precision=tp/max(1,tp+fp),recall=tp/max(1,pos),false_accept=fp/max(1,len(rows)-pos))
        c,_=judge('cal');d,ts=judge('dev');gates=[(float(t),jm(c,t)) for t in np.linspace(.5,1,51)];passed=[a for a in gates if a[1]['precision']>=.95 and a[1]['recall']>=.4 and a[1]['false_accept']<=.02]
        t,cr=max(passed,key=lambda a:a[1]['recall']) if passed else (1.01,jm(c,1.01));dr=jm(d,t)
        emit(experiment='lena_judge_pilot',model=key,threshold=t,cal=cr,dev=dr,p95_ms=float(np.percentile(ts,95)),gate=bool(passed and dr['precision']>=.95 and dr['recall']>=.4 and dr['false_accept']<=.02),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,release_eligible=False,scope='tiny authored binary test, not independent human judgement or d1 inference')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',choices=['granite350'],required=True);run(p.parse_args().key)
