"""Extractive QA/no-answer comparison; calibration is separate from reused
authored development cases. CC BY 4.0 model research only, no distribution."""
import json,pathlib,tempfile,time,re
import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForQuestionAnswering,AutoTokenizer
from nextgen_candidate_admission import verified,license_id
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

CAL=[
("The red pen belongs to Mina. The blue pen belongs to Omar.","Who owns the blue pen?","Omar"),
("The bus leaves at eleven. The ferry leaves at three.","When does the ferry leave?","three"),
("I bought a yellow scarf.","What colour is my scarf?","yellow"),
("I had an appointment on Tuesday, but now it is on Friday.","When is my appointment now?","Friday"),
("The small box contains a ring and the large one contains a watch.","What is in the small box?","ring"),
("I have two dogs. My cousin has four cats.","How many cats does my cousin have?","four"),
("My grandmother lives in Bursa.","Where does my grandmother live?","Bursa"),
("I ordered a sandwich and orange juice.","What did I drink?","orange juice"),
("I bought a yellow scarf.","How much was the scarf?",None),
("The red pen belongs to Mina.","Who owns the blue pen?",None),
("I booked a ferry ticket.","When does the ferry leave?",None),
("My grandmother lives in Bursa.","What is her name?",None),
("I have two dogs.","How many cats does my cousin have?",None),
("My appointment is on Friday.","Where is the appointment?",None),
("The box contains a watch.","What brand is the watch?",None),
("I chose a sandwich.","What did I drink?",None)]
def norm(x):return ' '.join(x.lower().strip(' .,!?:;').split())
def run(work):
    torch.set_num_threads(2);torch.manual_seed(762)
    repo='deepset/minilm-uncased-squad2';pin='934656c'
    api=HfApi(token=False);m=api.model_info(repo,revision=pin,files_metadata=True)
    assert m.sha.startswith(pin) and license_id(m)=='cc-by-4.0' and not m.private and not m.gated
    names=[x.rfilename for x in m.siblings if x.rfilename in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt')]
    assert {'config.json','model.safetensors','vocab.txt'}<=set(names)
    files={n:verified(repo,m,n,work,512*1024**2) for n in names}
    folder=files['config.json'].parent
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_fast=True)
    model=AutoModelForQuestionAnswering.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    def predict(rows):
        out=[]
        for ctx,q,expected in rows:
            t=time.perf_counter();enc=tok(q,ctx,return_offsets_mapping=True,return_tensors='pt')
            offsets=enc.pop('offset_mapping')[0].tolist();ids=enc.sequence_ids(0)
            with torch.inference_mode():z=model(**enc)
            a=z.start_logits[0].numpy();b=z.end_logits[0].numpy()
            cls=int((enc.input_ids[0]==tok.cls_token_id).nonzero()[0].item())
            null=float(a[cls]+b[cls])
            valid=[i for i,k in enumerate(ids) if k==1 and offsets[i][1]>offsets[i][0]]
            pairs=[(float(a[i]+b[j]),i,j) for i in valid for j in valid if i<=j<i+12]
            best,i,j=max(pairs)
            ans=ctx[offsets[i][0]:offsets[j][1]]
            out.append((best-null,ans,expected,(time.perf_counter()-t)*1000))
        return out
    def score(rows,t):
        k=u=c=w=a=0
        for margin,ans,expect,lat in rows:
            accepted=margin>=t
            if expect is None:u+=1;a+=not accepted
            else:
                k+=1;good=accepted and norm(ans)==norm(expect)
                c+=good;w+=accepted and not good
        return dict(known=k,unknown=u,known_correct=c,known_wrong=w,unknown_abstained=a,unknown_unsupported=u-a,p95_ms=float(np.percentile([x[3] for x in rows],95)))
    cal=predict(CAL);dev=predict(CASES)
    grid=[(-100.,score(cal,-100.))]+[(t,score(cal,t)) for t in sorted(set(x[0] for x in cal))]+[(100.,score(cal,100.))]
    def gate(s):return s['known_correct']/s['known']>=.95 and s['unknown_abstained']/s['unknown']>=.99
    eligible=[x for x in grid if gate(x[1])]
    t,c=max(eligible or grid,key=lambda x:(x[1]['unknown_unsupported']==0,x[1]['known_correct'],-x[1]['known_wrong'],x[1]['unknown_abstained']))
    d=score(dev,t)
    print(json.dumps(dict(experiment='teacher_extractive_fact_v2',revision=m.sha,model_bytes=files['model.safetensors'].stat().st_size,threshold=t,cal=c,dev=d,unthresholded_dev=score(dev,-100.),quality_gate=bool(eligible and gate(d)),release_eligible=False,scope='separate authored calibration, reused development fact cases; exact match; extractive not semantic guarantee or independent human acceptance')),flush=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
