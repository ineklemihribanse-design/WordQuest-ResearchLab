"""Frozen Qwen grammar correction agreement pilot; no independent acceptance."""
import difflib,hashlib,json,pathlib,re,tempfile,time
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from v7_source_intake import checked,license_of
from v7_grammar_lapsus import norm
from llama_cpp import Llama
from voice_real_pilot import license_is
from streaming_zipformer_queue import verify_file
def words(t):return tuple(re.findall(r"\w+(?:['’]\w+)?|[^\w\s]",t))
def render(a):return re.sub(r"\s+([.,!?;:%)])",r"\1"," ".join(a))
def anchors(a):return tuple(w.lower() for w in a if re.fullmatch(r"\d+|not|never|no|before|after|always|left|right",w,re.I))
def run(work):
    api=HfApi(token=False);repo='morenolq/lapsus';rev='bd5067e0378baa131417cdfd5608bdd2be41d079'
    m=api.dataset_info(repo,revision=rev,files_metadata=True)
    assert license_of(m)=='cc-by-2.0' and not m.private and not m.gated
    fs={s.rfilename:s for s in m.siblings}
    card=checked(repo,rev,fs['README.md'],work).read_text()
    assert 'CC0' in card and 'Apache-2.0' in card
    checked(repo,rev,fs['ATTRIBUTION.md'],work)
    data={k:[] for k in ('rules','rank','cal','dev')};seen_ids=set();seen_text=set();seen_clean=set()
    for split in ('train','validation'):
        shards=[s for s in m.siblings if s.rfilename.startswith('en/') and pathlib.PurePosixPath(s.rfilename).name.startswith(split) and s.rfilename.endswith('.parquet') and isinstance(s.size,int) and 0<s.size<=32*1024**2]
        assert shards
        for s in shards:
            p=checked(repo,rev,s,work)
            for b in pq.ParquetFile(p).iter_batches(batch_size=512,columns=['lang','text','clean_text','source_id','license']):
                for r in b.to_pylist():
                    if r['lang']!='en' or r['license']!='CC0-1.0':continue
                    a,c=words(norm(r['text'])),words(norm(r['clean_text']));sid=str(r['source_id'])
                    if not a or not c or max(len(a),len(c))>64 or sid in seen_ids or a in seen_text or c in seen_clean:continue
                    seen_ids.add(sid);seen_text.add(a);seen_clean.add(c)
                    h=int(hashlib.sha256(' '.join(c).encode()).hexdigest()[:8],16)
                    k=('rules' if h%5!=0 else 'rank') if split=='train' else ('cal' if h%2==0 else 'dev')
                    data[k].append((a,c))
    assert len(data['rules'])>=5000 and len(data['rank'])>=1000 and min(len(data['cal']),len(data['dev']))>=300
    size='0.6B'
    orig={'0.6B':'c1899de289a04d12100db370d81485cdf75e47ca','1.7B':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'}[size]
    o=api.model_info('Qwen/Qwen3-'+size,revision=orig,files_metadata=True)
    assert o.sha==orig and license_is(o.card_data.license,'apache-2.0') and not o.private and not o.gated
    repo='ggml-org/Qwen3-'+size+'-GGUF';rev={'0.6B':'afe8ad3577aa22500b3cd1c880f153b3b0e1cae8','1.7B':'daeb8e2d528a760970442092f6bf1e55c3b659eb'}[size]
    m=api.model_info(repo,revision=rev,files_metadata=True);assert m.sha==rev and not m.private and not m.gated
    quant={'0.6B':'-Q8_0.gguf','1.7B':'-Q4_K_M.gguf'}[size]
    names=[x.rfilename for x in m.siblings if x.rfilename.endswith(quant)];assert len(names)==1
    p=verify_file(api,repo,m,names[0],work,'model')
    llm=Llama(model_path=str(p),n_ctx=1536,n_threads=2,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    def sample(rows):
        return [x for v in (False,True) for x in sorted([x for x in rows if (x[0]==x[1])==v],key=lambda x:hashlib.sha256(('qwen-pilot:'+' '.join(x[1])).encode()).hexdigest())[:80]]
    def predict(rows):
        out=[]
        for a,c in rows:
            text=render(a);vs=[];lat=[]
            for system in ('Correct English grammar only. Preserve meaning and all facts. If already correct, repeat unchanged. Output only the full corrected sentence.','You are a careful English copy editor. Make the smallest necessary grammatical changes. Do not paraphrase, explain or change meaning. Return the sentence only.'):
                safe=text.replace('<',' ').replace('>',' ')
                prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{safe}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                llm.reset();t=time.perf_counter()
                raw=llm(prompt,max_tokens=96,temperature=0,stop=['<|im_end|>','<|endoftext|>'])['choices'][0]['text'].strip()
                lat.append((time.perf_counter()-t)*1000)
                v=words(norm(raw)) if raw and '\n' not in raw and '<|' not in raw else a
                if not v or len(v)>64 or anchors(v)!=anchors(a):v=a
                vs.append(v)
            out.append((a,c,vs,lat))
        return out
    def score(rows,arm,limit):
        tp=fp=pos=valid=vc=oracle=0
        for a,c,vs,lat in rows:
            pos+=a!=c;valid+=a==c;oracle+=a!=c and c in vs
            v=vs[0] if arm=='single' or vs[0]==vs[1] else a
            count=sum(max(j-i,l-k) for op,i,j,k,l in difflib.SequenceMatcher(None,a,v,autojunk=False).get_opcodes() if op!='equal')
            if count>limit:v=a
            good=v==c and a!=c;tp+=good;fp+=v!=a and not good;vc+=a==c and v!=a
        return dict(rows=len(rows),positives=pos,valid=valid,tp=tp,fp=fp,precision=tp/max(1,tp+fp),recall=tp/max(1,pos),valid_false=vc/max(1,valid),oracle=oracle/max(1,pos))
    def gate(d):return d['precision']>=.95 and d['recall']>=.4 and d['valid_false']<=.02 and d['tp']>=20
    cal=predict(sample(data['cal']));dev=predict(sample(data['dev']))
    for arm in ('single','agreement'):
        opts=[(n,score(cal,arm,n)) for n in (0,1,2,3,5,64)]
        good=[z for z in opts if gate(z[1])]
        n,c=max(good,key=lambda z:z[1]['recall']) if good else opts[0]
        d=score(dev,arm,n)
        print(json.dumps(dict(experiment='grammar_qwen_agreement_v1',arm=arm,selected_max_edits=n,cal=c,dev=d,cal_grid=[dict(max_edits=k,**v) for k,v in opts],dev_unrestricted=score(dev,arm,64),p95_two_prompt_ms=float(np.percentile([sum(x[3]) for x in dev],95)),quality_gate=bool(good and gate(d)),release_eligible=False,scope='sampled reused CC0 synthetic split, exact reference proxy, no training or independent learner'),allow_nan=False),flush=True)
    llm.close()
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
