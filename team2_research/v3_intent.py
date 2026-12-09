"""Teacher intent V3: controlled bilingual families + CLINC OOS real negatives.
Frozen MIT E5 embeddings, sparse baseline, KNN/prototypes, calibrated gates.
Author-created teacher phrases are NOT independently labelled learner data.
"""
import argparse,hashlib,json,pathlib,time,unicodedata,re
import numpy as np
from voice_real_pilot import out,download,license_is
FAMILIES={
'repeat':['say that again','repeat the sentence','could I hear it once more','bir daha söyler misin','tekrar eder misin','can you say it one more time'],
'slow':['speak more slowly','you are going too fast','reduce your speaking speed','daha yavaş konuş','biraz yavaş anlat','could you talk at a slower pace'],
'meaning':['define this word','what does it mean','explain this expression','bu kelime ne demek','anlamını açıklar mısın','what is the meaning of that term'],
'example':['give me an example','show an example sentence','use it in a sentence','bir örnek ver','örnek cümle kur','could you illustrate that'],
'translate_tr':['translate this into Turkish','what is this in Turkish','say it in my native language Turkish','Türkçeye çevir','Türkçe karşılığı nedir','how would you say this in Turkish'],
'translate_en':['translate this into English','how do I say this in English','give the English equivalent','İngilizceye çevir','İngilizcesi nedir','what is the English translation'],
'hint':['give me a clue','I need a hint','help me find the answer','ipucu ver','küçük bir ipucu istiyorum','point me in the right direction'],
'no_answer':['do not reveal the solution','let me find it myself','do not tell me the answer','cevabı söyleme','kendim çözmek istiyorum','keep the answer hidden'],
'correct':['correct my sentence','check my grammar','tell me if I made a mistake','cümlemi düzelt','hatamı kontrol et','could you correct what I said'],
'explain_error':['why is my answer wrong','explain my mistake','why is that incorrect','hatamın nedenini açıkla','neden yanlış yaptım','what rule did I break'],
'change_topic':['talk about something else','switch to another topic','I want a different subject','konuyu değiştir','başka konu seçelim','let us discuss a different subject'],
'think':['let me think','I need time to remember','I am considering my answer','düşünmek istiyorum','bir düşüneyim','give me time to figure it out'],
'clarify':['I do not understand','that explanation is unclear','I am confused','anlamadım','kafam karıştı','I cannot follow that explanation'],
'wait':['wait a moment','hold on a second','please pause here','biraz bekle','dur bir dakika','give me a moment before continuing'],
'end':['end the lesson','I am done for today','let us finish studying','dersi bitir','bugünlük yeter','I want to stop the lesson'],
'harder':['make it more difficult','ask a harder question','give me a greater challenge','daha zor soru sor','seviyeyi yükselt','increase the difficulty'],
'easier':['make it easier','ask a simpler question','lower the difficulty','daha kolay soru sor','seviyeyi düşür','give me a less challenging exercise'],
'continue':['continue the conversation','move on to the next question','let us keep going','devam edelim','sonraki soruya geç','carry on with the lesson'],
'pronounce':['how is this word pronounced','say the pronunciation','show me how to pronounce it','nasıl telaffuz edilir','telaffuzunu söyle','how should I say this word aloud'],
'spell':['how do you spell it','spell that word','give me the spelling','nasıl yazılır','harf harf söyle','what are the letters in this word'],
'grammar_rule':['explain this grammar rule','teach me the tense','what is the rule here','gramer kuralını anlat','bu dil bilgisi kuralı nedir','explain the grammatical construction'],
'roleplay':['let us roleplay','practice a conversation at a restaurant','pretend we are at a shop','rol yapalım','bir diyalog canlandıralım','act out a situation with me'],
'quiz':['test me','give me a quiz','ask me practice questions','beni test et','alıştırma sorusu sor','give me a short knowledge check'],
'summary':['summarize the lesson','recap what we learned','review the main points','dersi özetle','öğrendiklerimizi toparla','give me a quick recap'],
'progress':['how am I doing','show my progress','what have I improved','ilerlemem nasıl','ne kadar geliştim','tell me how I am progressing'],
'feedback':['give me feedback','evaluate my performance','tell me how I did','geri bildirim ver','performansımı değerlendir','comment on my performance'],
'listen':['I want listening practice','play a listening exercise','let me practice listening','dinleme çalışalım','dinleme egzersizi yapalım','give me something to listen to'],
'speak':['I want speaking practice','let me practice talking','ask me to speak','konuşma çalışalım','konuşma pratiği yapmak istiyorum','help me practice speaking'],
'vocab':['teach me new vocabulary','I want to learn new words','give me vocabulary practice','kelime öğret','yeni kelimeler öğrenelim','help me build my vocabulary'],
'review':['review my old words','practice what I learned before','repeat previous topics','eski kelimeleri tekrar edelim','önceki konuları çalışalım','let us revise earlier material']}
def norm(x):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',x).casefold()))
def run(work):
    import torch
    from huggingface_hub import HfApi,snapshot_download
    from transformers import AutoTokenizer,AutoModel
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion,make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import normalize
    from scipy.special import softmax
    from streaming_zipformer_queue import verify_file
    torch.set_num_threads(1);torch.manual_seed(762)
    groups=[[],[],[]];seen=set()
    def add(i,x,y):
        n=norm(x)
        if n and n not in seen:groups[i].append((x,y));seen.add(n)
    # Hold out phrase families, never suffix variants of same phrase across groups.
    for k,v in FAMILIES.items():
        for j,p in enumerate(v):
            i=0 if j<4 else j-3
            for suffix in ('',' please',' Lena',' for this lesson',' lütfen'):add(i,p+suffix,k)
    root='https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/'
    p=work/'license';download(root+'LICENSE',p);assert '3.0' in p.read_text()
    p=work/'clinc.json';download(root+'data/data_full.json',p);d=json.loads(p.read_text())
    # Generic, non-teaching assistant examples are a deliberately separate OOS domain.
    # Exclude education-like overlap conservatively; human adjudication still needed.
    block=re.compile(r'\b(teach|lesson|learn|study|translate|spell|repeat|explain|grammar|word|language|english|turkish|quiz|practice|speak|slow|wait|stop|hint|example|mean|progress)\b',re.I)
    for i,keys in enumerate([('train','oos_train'),('val','oos_val'),('test','oos_test')]):
        rng=np.random.default_rng(762+i);rows=sum([d[k] for k in keys],[])
        for j in rng.permutation(len(rows))[:2500 if i==0 else 1000]:
            x,y=rows[j]
            if not block.search(x):add(i,x,'other')
    assert len(FAMILIES)==30 and all(len(g)>100 for g in groups)
    classes=sorted(set(y for _,y in groups[0]));assert len(classes)==31
    out(dict(event='intent_v3_coverage',classes=30,fit=len(groups[0]),cal=len(groups[1]),dev=len(groups[2]),scope='authored learner requests; CLINC real generic negatives, not independent learner requests'))
    def score(rows,pred,confidence,t):
        y=np.array([y for x,y in rows]);pred=np.array(pred);accepted=(confidence>=t)&(pred!='other');known=y!='other';good=(pred==y)&known
        tp=int((accepted&good).sum());fp=int((accepted&~good).sum());oos=int((accepted&~known).sum())
        return dict(tp=tp,fp=fp,fn=int(known.sum())-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(known.sum()),unknown_false_accept=oos/int((~known).sum()),accepted=int(accepted.sum()))
    def calibrate(name,cp,cc,dp,dc,fit_s):
        choices=[(float(t),score(groups[1],cp,cc,t)) for t in np.linspace(.1,.99,40)]
        ok=[(t,r) for t,r in choices if (r['precision'] or 0)>=.98 and r['unknown_false_accept']<=.02 and r['tp']>=20]
        t,r=max(ok or choices,key=lambda z:((z[1]['recall'] if ok else z[1]['precision'] or 0),z[1]['recall']))
        out(dict(experiment='intent_v3_'+name,train_s=fit_s,cal_gate=bool(ok),threshold=t,cal=r,dev=score(groups[2],dp,dc,t),release_eligible=False))
    t=time.monotonic();sparse=make_pipeline(FeatureUnion([('w',TfidfVectorizer(ngram_range=(1,2))),('c',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))]),LogisticRegression(C=10,class_weight='balanced',max_iter=300,random_state=762))
    sparse.fit([x for x,y in groups[0]],[y for x,y in groups[0]]);elapsed=time.monotonic()-t
    p,q=[sparse.predict_proba([x for x,y in g]) for g in groups[1:]]
    calibrate('sparse',sparse.classes_[p.argmax(1)],p.max(1),sparse.classes_[q.argmax(1)],q.max(1),elapsed)
    api=HfApi(token=False);repo='intfloat/multilingual-e5-small';m=api.model_info(repo,files_metadata=True);assert license_is(m.card_data.license,'mit')
    allowed=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model']
    names=[s.rfilename for s in m.siblings if s.rfilename in allowed];assert 'model.safetensors' in names
    files={n:verify_file(api,repo,m,n,work,'model') for n in names};base=files['config.json'].parent
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False);model=AutoModel.from_pretrained(base,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    def embed(g):
        result=[]
        with torch.inference_mode():
            for i in range(0,len(g),32):
                b=tokenizer(['query: '+x for x,y in g[i:i+32]],max_length=96,truncation=True,padding=True,return_tensors='pt')
                z=model(**b).last_hidden_state;mask=b['attention_mask'].unsqueeze(-1);result.append(((z*mask).sum(1)/mask.sum(1)).numpy())
        return normalize(np.concatenate(result))
    start=time.monotonic();X,C,D=[embed(g) for g in groups];out(dict(event='intent_embeddings',seconds=time.monotonic()-start,revision=m.sha,rows=sum(len(g) for g in groups)))
    y=np.array([y for _,y in groups[0]])
    for name,est in [('e5_logistic',LogisticRegression(C=20,class_weight='balanced',max_iter=300,random_state=762)),('e5_knn',KNeighborsClassifier(n_neighbors=7,metric='cosine',weights='distance'))]:
        start=time.monotonic();est.fit(X,y);elapsed=time.monotonic()-start
        p,q=est.predict_proba(C),est.predict_proba(D)
        calibrate(name,est.classes_[p.argmax(1)],p.max(1),est.classes_[q.argmax(1)],q.max(1),elapsed)
    # Temperature scaling of E5 logistic, temperature only on calibration labels.
    est=LogisticRegression(C=20,class_weight='balanced',max_iter=300,random_state=762).fit(X,y)
    cl=est.decision_function(C);dl=est.decision_function(D);cy=np.searchsorted(est.classes_,[y for _,y in groups[1]])
    temps=(.5,.75,1.,1.5,2.,3.)
    temp=min(temps,key=lambda t:-np.log(np.maximum(softmax(cl/t,axis=1)[np.arange(len(cy)),cy],1e-12)).mean())
    p,q=softmax(cl/temp,axis=1),softmax(dl/temp,axis=1)
    calibrate('e5_temperature',est.classes_[p.argmax(1)],p.max(1),est.classes_[q.argmax(1)],q.max(1),0.)
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
