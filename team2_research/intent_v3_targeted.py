"""Lena Intent V3: authored English/Turkish request families plus real banking OOS.
Phrase-family holdout, no human learner accuracy claim. Public train only.
"""
import argparse,pathlib,hashlib,re,unicodedata,time,collections
import numpy as np
from voice_real_pilot import out,license_is
from streaming_zipformer_queue import verify_file
FAMILIES={
'repeat':['say that again','repeat the sentence','can I hear it once more','could you say it a second time','one more repetition','tekrar eder misin'],
'slow':['speak slowly','slow down a little','your speech is too fast','could you lower your speaking speed','not so quickly','daha yavaş konuş'],
'meaning':['what does this word mean','define the expression','explain this vocabulary','what is the definition','tell me its meaning','bu kelime ne demek'],
'example':['give an example','show me a sample sentence','use it in context','can I see an illustration in a sentence','provide another example','örnek cümle ver'],
'translate_tr':['translate into Turkish','say that in Turkish','give the Turkish equivalent','how would you express it in Turkish','Turkish translation please','Türkçeye çevir'],
'translate_en':['translate into English','say it in English','give the English equivalent','how do you express this in English','English translation please','İngilizceye çevir'],
'hint':['give me a hint','help me find the answer','a small clue please','point me in the right direction','can you nudge me toward the solution','ipucu ver'],
'no_answer':['do not reveal the answer','let me solve it myself','please keep the solution secret','no answer yet','do not tell me the solution','cevabı söyleme'],
'correct':['correct my sentence','please check my English','tell me if I made a mistake','can you review what I said','check my grammar','cümlemi düzelt'],
'explain_error':['why is that wrong','explain my mistake','why did you correct it','tell me the reason for the error','what rule did I break','hatamın nedenini açıkla'],
'change_topic':['switch topics','talk about something else','can we discuss a different subject','let us change the subject','choose a new theme','konuyu değiştir'],
'wait':['give me a moment','let me think','hold on please','I need some time to answer','wait a little longer','biraz bekle'],
'confused':['I do not understand','I am confused','this is unclear to me','I cannot follow the explanation','I am lost','anlamadım'],
'end':['end the lesson','finish for today','stop our session','I want to leave the class','let us call it a day','dersi bitir'],
'harder':['give me a harder question','make it more challenging','raise the difficulty','can we try a tougher exercise','increase the level','daha zor soru sor'],
'easier':['give me an easier question','make it simpler','lower the difficulty','can we do a less difficult task','reduce the level','daha kolay soru sor'],
'continue':['next question please','continue our lesson','let us move on','keep the conversation going','ask me another question','devam edelim'],
'pronounce':['how do you pronounce this word','say the word aloud','help me with its pronunciation','how should this sound','show me the correct pronunciation','nasıl telaffuz edilir'],
'spell':['how is that spelled','spell the word please','show me the letters','what is the spelling','write each letter for me','nasıl yazılır'],
'practice':['let me practise this word','give me a practice activity','I want to rehearse that expression','can we train this skill','let us do an exercise','alıştırma yapalım'],
'roleplay':['let us role play','pretend we are at a restaurant','act out a conversation with me','can we simulate a dialogue','play a character with me','rol yapalım'],
'quiz':['quiz me','test my knowledge','give me a short assessment','ask me a test question','can we do a quick quiz','beni test et'],
'review':['review what we learned','summarize the lesson','go over the previous material','recap our session','remind me of the key points','dersi özetle'],
'grammar_rule':['explain this grammar rule','teach me this tense','how does this grammatical structure work','show the rule for this construction','tell me how this tense is formed','gramer kuralını anlat'],
'synonym':['give me a synonym','what is another word for this','find a word with similar meaning','suggest an equivalent expression','what else can I say instead','eş anlamlısını söyle'],
'antonym':['give me the opposite word','what is the antonym','find a word with opposite meaning','what is the reverse meaning','suggest a contrasting word','zıt anlamlısını söyle'],
'feedback':['how did I do','give me feedback on this lesson','tell me how I performed','evaluate my progress today','what should I improve','geri bildirim ver'],
'confidence':['I am nervous about speaking','I feel embarrassed when I make mistakes','I am afraid to speak English','I lack confidence in conversation','I get anxious when I talk','konuşmaya çekiniyorum'],
'pause_correction':['stop correcting every sentence','let me speak without correction','save feedback until the end','do not interrupt to correct me','please postpone corrections','şimdi düzeltme yapma'],
'resume_correction':['you can correct me again','resume giving corrections','please start pointing out mistakes','feedback during speech is fine now','turn corrections back on','düzeltmelere devam et']}
# Turkish variants are a distinct held-out phrase family; do not call this a balanced bilingual gold set.
def norm(x):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',x).casefold()))
def run(work):
    import pyarrow.parquet as pq,torch
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer,AutoModel
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline,FeatureUnion
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    api=HfApi(token=False);repo='PolyAI/banking77';meta=api.dataset_info(repo,files_metadata=True);assert license_is(meta.card_data.license,'cc-by-4.0')
    names=[s.rfilename for s in meta.siblings if '/train-' in s.rfilename and s.rfilename.endswith('.parquet')];assert names
    groups={s:[] for s in ('fit','cal','dev')};seen=set()
    for k,phrases in FAMILIES.items():
        for i,phrase in enumerate(phrases):
            split='fit' if i<4 else 'cal' if i==4 else 'dev'
            for suffix in ('',' please',' Lena'):
                text=phrase+suffix;n=norm(text)
                assert n not in seen;seen.add(n);groups[split].append((text,k))
    limits={'fit':1500,'cal':300,'dev':300};n_oos=collections.Counter()
    for name in names:
        path=verify_file(api,repo,meta,name,work,'dataset')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=['text']):
            for row in batch.to_pylist():
                t=row['text'];n=norm(t)
                if not n or n in seen:continue
                h=int(hashlib.sha256(n.encode()).hexdigest()[:8],16)%100
                split='fit' if h<70 else 'cal' if h<85 else 'dev'
                if n_oos[split]>=limits[split]:continue
                seen.add(n);groups[split].append((t,'oos'));n_oos[split]+=1
    assert all(n_oos[s]>=100 for s in limits)
    out(dict(event='intent_v3_coverage',classes=len(FAMILIES),records={s:len(v) for s,v in groups.items()},real_banking_oos=dict(n_oos),source_revision=meta.sha,scope='authored teacher phrases, real unrelated banking negatives; Turkish held out; not learner gold'))
    def evaluate(y,p,classes,t):
        pred=classes[p.argmax(1)];known=y!='oos';accept=(p.max(1)>=t)&(pred!='oos');correct=(pred==y)&known
        tp=int((accept&correct).sum());fp=int((accept&~correct).sum())
        return dict(tp=tp,fp=fp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(known.sum()),oos_false_accept=float((accept&~known).sum()/(~known).sum()),coverage=float(accept.mean()))
    def compare(name,m,x,c,d):
        y=np.array([y for _,y in groups['fit']]);cy=np.array([y for _,y in groups['cal']]);dy=np.array([y for _,y in groups['dev']])
        start=time.monotonic();m.fit(x,y);secs=time.monotonic()-start
        cp=m.predict_proba(c);dp=m.predict_proba(d)
        opts=[(float(t),evaluate(cy,cp,m.classes_,t)) for t in np.arange(.1,.991,.025)]
        good=[(t,r) for t,r in opts if (r['precision'] or 0)>=.98 and r['oos_false_accept']<=.02 and r['tp']>=10]
        t,r=max(good or opts,key=lambda z:(z[1]['recall'] if good else z[1]['precision'] or 0))
        out(dict(experiment='intent_v3_'+name,train_seconds=secs,threshold=t,cal_gate=bool(good),cal=r,dev=evaluate(dy,dp,m.classes_,t),scope='development only; Turkish held-out domain shift'))
    x,c,d=([t for t,y in groups[s]] for s in ('fit','cal','dev'))
    compare('tfidf',make_pipeline(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2))),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))]),LogisticRegression(C=10,class_weight='balanced',max_iter=300,random_state=762)),x,c,d)
    repo='intfloat/multilingual-e5-small';meta=api.model_info(repo,files_metadata=True);assert license_is(meta.card_data.license,'mit')
    names=[n for n in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model') if any(s.rfilename==n for s in meta.siblings)]
    f={n:verify_file(api,repo,meta,n,work,'model') for n in names};root=f['config.json'].parent
    torch.set_num_threads(1);tok=AutoTokenizer.from_pretrained(root,local_files_only=True);m=AutoModel.from_pretrained(root,local_files_only=True,use_safetensors=True).eval()
    def encode(rows):
        result=[]
        with torch.inference_mode():
            for j in range(0,len(rows),32):
                b=tok(['query: '+t for t in rows[j:j+32]],padding=True,truncation=True,max_length=96,return_tensors='pt')
                z=m(**b).last_hidden_state;mask=b.attention_mask.unsqueeze(-1);v=(z*mask).sum(1)/mask.sum(1).clamp(min=1)
                result.append(torch.nn.functional.normalize(v,p=2,dim=1).numpy())
        return np.concatenate(result)
    start=time.monotonic();x,c,d=map(encode,(x,c,d));out(dict(event='intent_embeddings',revision=meta.sha,records=len(x)+len(c)+len(d),seconds=time.monotonic()-start))
    compare('e5_logistic',LogisticRegression(C=15,class_weight='balanced',max_iter=300,random_state=762),x,c,d)
    compare('e5_knn',KNeighborsClassifier(n_neighbors=5,weights='distance',metric='cosine'),x,c,d)
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
