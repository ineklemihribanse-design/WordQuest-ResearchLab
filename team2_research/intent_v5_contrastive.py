"""Balanced bilingual Lena intents. Frozen multilingual E5 + supervised contrastive
projection (not full SetFit body fine-tuning). Authored groups, BANKING77 OOS.
Calibration and dev use separate phrase families; synthetic, not human learner gold.
"""
import argparse,pathlib,hashlib,collections,time
import numpy as np
from intent_v3_targeted import FAMILIES,norm
from voice_real_pilot import out,license_is
from streaming_zipformer_queue import verify_file
from reliability_v5 import upper,ece
TR={
'repeat':['bir daha söyle','cümleyi yeniden oku','tekrarlar mısın','aynı şeyi yeniden duymak istiyorum','az önce söylediğini bir kez daha söyler misin'],
'slow':['yavaş anlat','hızını biraz azalt','çok hızlı konuşuyorsun','konuşma temponu düşür','daha ağır ağır söyleyebilir misin'],
'meaning':['anlamı nedir','bu sözcüğü tanımlar mısın','bu ifadenin manası ne','bana kelimenin anlamını açıkla','bu tabir ne anlama geliyor'],
'example':['bir örnek göster','cümle içinde kullan','başka bir örnek istiyorum','örnek bir ifade kurar mısın','bunu kullanarak bir cümle oluştur'],
'translate_tr':['Türkçe karşılığını ver','bunu Türkçe söyle','Türkçesi nasıl olur','Türkçe tercümesini istiyorum','bu ifadeyi ana dilime Türkçeye aktar'],
'translate_en':['İngilizce karşılığını ver','bunu İngilizce söyle','İngilizcesi nasıl olur','İngilizce tercümesini istiyorum','bu ifadeyi İngilizceye aktarır mısın'],
'hint':['ufak bir ipucu istiyorum','çözümü bulmama yardım et','bana küçük bir işaret ver','biraz yol göster','çözüme yaklaşmam için bir ipucu verir misin'],
'no_answer':['yanıtı açıklama','kendim çözeyim','sonucu henüz söyleme','çözümü benden sakla','doğru cevabı öğrenmeden denemek istiyorum'],
'correct':['cümlemi kontrol et','İngilizcemde hata var mı','yanlışımı düzelt','söylediklerimde hata bul','kurduğum cümle doğru mu bakar mısın'],
'explain_error':['niçin yanlış oldu','yanlışımın sebebi ne','neden beni düzelttin','hangi kuralı ihlal ettim','düzeltmenin gerekçesini anlatır mısın'],
'change_topic':['başka şey konuşalım','konudan sıkıldım başka konu olsun','yeni bir konu aç','farklı bir şey tartışalım','sohbetin konusunu değiştirebilir miyiz'],
'wait':['bir dakika düşünmem lazım','az bekler misin','henüz hazır değilim biraz zaman','cevap için süre istiyorum','düşünmeme biraz daha izin ver'],
'confused':['hiçbir şey anlamadım','kafam karıştı','anlattığını takip edemedim','bu bana çok karışık geldi','açıklamayı kavrayamıyorum'],
'end':['bugünlük yeter','dersi kapatalım','oturumu sonlandır','şimdilik vedalaşalım','artık dersten çıkmak istiyorum'],
'harder':['seviyeyi yükselt','zorlaştırabilir misin','daha çetin bir alıştırma ver','bir üst zorluk seviyesine geçelim','beni biraz daha zorlayacak soru sor'],
'easier':['seviyeyi düşür','basitleştirir misin','daha basit bir alıştırma ver','bir alt zorluk seviyesine geçelim','bana daha rahat çözebileceğim soru sor'],
'continue':['sıradaki soruya geç','derse devam et','bir sonraki soruyu sor','kaldığımız yerden ilerleyelim','sohbetimizi sürdürelim'],
'pronounce':['bu sözcük nasıl okunur','sesli söylemeyi öğret','kelimenin söylenişini göster','doğru sesletimi nedir','bu ifadeyi nasıl seslendireceğimi anlat'],
'spell':['harflerini tek tek söyle','kelimenin yazılışı nedir','hecele lütfen','nasıl yazıldığını göster','bu sözcük hangi harflerden oluşuyor'],
'practice':['biraz pratik yapmak istiyorum','bunu çalışalım','alıştırma ver','bu beceriyi geliştirelim','kelimeyi pekiştirmek için etkinlik yapalım'],
'roleplay':['bir rol canlandıralım','restoranda olduğumuzu düşün','karakterlere bürünelim','karşılıklı bir diyalog oynayalım','hayali bir durum üzerinden konuşalım'],
'quiz':['bana küçük sınav yap','bilgimi ölç','kısa bir test ver','sorularla beni değerlendir','ne öğrendiğimi sınavla kontrol edelim'],
'review':['öğrendiklerimizi gözden geçirelim','dersin özetini çıkar','geçen konuları hatırlat','ana noktaları tekrar anlat','bugünkü öğrendiklerimizi toparla'],
'grammar_rule':['bu dil bilgisi kuralı nedir','zamanın yapısını öğret','gramer yapısı nasıl kurulur','bu yapının kuralını göster','bu tense nasıl oluşturulur'],
'synonym':['benzer anlamlı kelime ver','bununla aynı manada sözcük','eş anlamı nedir','başka hangi kelimeyle söyleyebilirim','aynı anlamı taşıyan alternatif bir ifade istiyorum'],
'antonym':['karşıt anlamı nedir','ters anlamlı kelime ver','bunun zıddı ne','tam tersi manada sözcük söyle','karşıt bir kelime önerebilir misin'],
'feedback':['nasıl yaptım','performansım nasıldı','gelişimim hakkında yorum yap','hangi yönümü geliştirmeliyim','bugünkü çalışmamı değerlendirir misin'],
'confidence':['İngilizce konuşurken utanıyorum','hata yapmaktan korkuyorum','konuşmaya cesaretim yok','konuşunca heyecanlanıyorum','İngilizce konuşurken kendime güvenemiyorum'],
'pause_correction':['her cümlemi düzeltme','hataları sona bırak','konuşurken müdahale etme','şimdilik geri bildirim istemiyorum','düzeltmeden bitirmeme izin ver'],
'resume_correction':['artık hatalarımı söyleyebilirsin','geri bildirim vermeye yeniden başla','düzeltmeyi aç','yeniden yanlışlarımı belirt','bundan sonra tekrar düzeltme yapabilirsin']}
# Ambiguous near-domain non-action requests: do not infer a definite teacher action.
HARD={'fit':['I heard the word repeat in a song.','My brother speaks slowly.','We discussed a difficult question yesterday.','My teacher gave me an example.','Arkadaşım bana ipucu verdi.','Dün bir sınava girdim.'],
'cal':['I wrote the word grammar in my notebook.','The lesson ended yesterday.','I corrected my own homework last night.','Bir örnek gördüm ama bir şey istemiyorum.','Çeviri yapmayı seviyorum.'],
'dev':['I am talking about the word hint, not asking for one.','My teacher likes to ask questions.','I know what that means, thanks.','Sınav kelimesini öğrendim.','Dün daha yavaş yürüdüm.','Ders bitince eve gideceğim.']}
def run(work):
    import torch,pyarrow.parquet as pq
    from torch import nn
    from torch.nn import functional as F
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer,AutoModel
    from sklearn.linear_model import LogisticRegression
    assert set(TR)==set(FAMILIES)
    torch.set_num_threads(1);torch.manual_seed(762)
    data={s:[] for s in ('fit','cal','dev')};seen=set()
    def add(s,text,label,lang,group):
        n=norm(text)
        if not n or n in seen:return
        seen.add(n);data[s].append((text,label,lang,group))
    for k,v in FAMILIES.items():
        for lang,phrases in [('en',v[:5]),('tr',TR[k])]:
            for i,p in enumerate(phrases):
                s='fit' if i<3 else 'cal' if i==3 else 'dev';g=k+'/'+lang+'/'+str(i)
                add(s,p,k,lang,g)
                if s=='fit':
                    for prefix in (['please ','Lena, ','could you help me: ','for this lesson, '] if lang=='en' else ['lütfen ','Lena, ','rica etsem ','bu derste ']):add(s,prefix+p,k,lang,g)
    for s,v in HARD.items():
        for i,p in enumerate(v):add(s,p,'oos','near',s+'/hard/'+str(i))
    api=HfApi(token=False);repo='PolyAI/banking77';meta=api.dataset_info(repo,files_metadata=True);assert license_is(meta.card_data.license,'cc-by-4.0')
    limits={'fit':1200,'cal':300,'dev':300};n=collections.Counter()
    for x in meta.siblings:
        if '/train-' not in x.rfilename or not x.rfilename.endswith('.parquet'):continue
        p=verify_file(api,repo,meta,x.rfilename,work,'dataset')
        for batch in pq.ParquetFile(p).iter_batches(batch_size=256,columns=['text']):
            for r in batch.to_pylist():
                text=r['text'];key=norm(text);h=hashlib.sha256(key.encode()).hexdigest();i=int(h[:8],16)%100;s='fit' if i<70 else 'cal' if i<85 else 'dev'
                if n[s]>=limits[s] or key in seen:continue
                add(s,text,'oos','bank',h);n[s]+=1
    assert all(n[s]>=100 for s in limits)
    groups=[{r[3] for r in data[s]} for s in data];assert not any(groups[i]&groups[j] for i,j in [(0,1),(0,2),(1,2)])
    out(dict(event='intent_v5_coverage',records={s:len(v) for s,v in data.items()},known={s:sum(r[1]!='oos' for r in v) for s,v in data.items()},bank_oos=dict(n),scope='authored bilingual phrase families; real banking negatives'))
    repo='intfloat/multilingual-e5-small';m=api.model_info(repo,files_metadata=True);assert license_is(m.card_data.license,'mit')
    avail={s.rfilename for s in m.siblings};names=[n for n in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model') if n in avail]
    files={n:verify_file(api,repo,m,n,work,'model') for n in names};base=files['config.json'].parent
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False);body=AutoModel.from_pretrained(base,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    def encode(rows):
        result=[]
        with torch.inference_mode():
            for i in range(0,len(rows),32):
                b=tok(['query: '+r[0] for r in rows[i:i+32]],padding=True,truncation=True,max_length=96,return_tensors='pt')
                z=body(**b).last_hidden_state;w=b.attention_mask.unsqueeze(-1);result.append(F.normalize((z*w).sum(1)/w.sum(1).clamp(min=1),dim=1).numpy())
        return np.concatenate(result)
    x,c,d=[encode(data[s]) for s in ('fit','cal','dev')]
    y,cy,dy=[np.array([r[1] for r in data[s]]) for s in ('fit','cal','dev')]
    def score(p,classes,rows,labels,t):
        pred=classes[p.argmax(1)];a=(p.max(1)>=t)&(pred!='oos');known=labels!='oos';correct=(pred==labels)&known
        tp=int((a&correct).sum());fp=int((a&~correct).sum());fa=int((a&~known).sum());no=int((~known).sum())
        by={}
        for lang in ('en','tr','near','bank'):
            ix=np.array([r[2]==lang for r in rows]);k=ix&known
            if ix.any():by[lang]=dict(total=int(ix.sum()),accepted=int((a&ix).sum()),correct=int((a&correct&ix).sum()),recall=float((a&correct&k).sum()/k.sum()) if k.any() else None)
        return dict(tp=tp,fp=fp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(known.sum()),oos_false_accept=fa/no,coverage=float(a.mean()),by_language=by,conditional_error_upper_independent_row_assumption=upper(fp,tp+fp),oos_upper_independent_row_assumption=upper(fa,no))
    def compare(name,x,c,d):
        m=LogisticRegression(C=15,class_weight='balanced',max_iter=300,random_state=762);m.fit(x,y);cp=m.predict_proba(c);dp=m.predict_proba(d)
        opts=[(float(t),score(cp,m.classes_,data['cal'],cy,t)) for t in np.r_[np.arange(.1,.991,.025),1.01]]
        ok=[(t,r) for t,r in opts if (r['precision'] or 0)>=.98 and r['oos_false_accept']<=.02 and r['tp']>=10]
        # No feasible gate => abstain; show unconstrained best F1 only as diagnostic.
        if not ok:
            t,r=max(opts,key=lambda z:(2*(z[1]['precision'] or 0)*z[1]['recall']/max((z[1]['precision'] or 0)+z[1]['recall'],1e-9)))
        else:t,r=max(ok,key=lambda z:z[1]['recall'])
        report=score(dp,m.classes_,data['dev'],dy,t)
        # Formal risk claim blocked: authored paraphrases and banking groups not independent real learners.
        out(dict(experiment='intent_v5_'+name,threshold=t,cal_gate=bool(ok),cal=r,dev=report,dev_ece=ece((m.classes_[dp.argmax(1)]==dy).astype(int),dp.max(1)),quality_gate_pass=bool(ok and (report['precision'] or 0)>=.98 and report['recall']>=.85 and report['oos_false_accept']<=.02),release_eligible=False,scope='authored dev; row bounds diagnostic only'))
    compare('frozen_e5',x,c,d)
    # Supervised contrastive projection on balanced known classes with OOS as negatives.
    # Sample one positive pair from each class; random OOS examples are negatives,
    # never pulled into one semantically homogeneous cluster.
    index={k:np.flatnonzero(y==k) for k in sorted(set(y)-{'oos'})};neg=np.flatnonzero(y=='oos');rng=np.random.default_rng(762)
    proj=nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,64));opt=torch.optim.AdamW(proj.parameters(),lr=.001,weight_decay=.001)
    start=time.monotonic()
    for step in range(300):
        inds=[];labels=[]
        for j,k in enumerate(index):
            inds.extend(rng.choice(index[k],size=2,replace=False));labels.extend([j,j])
        inds.extend(rng.choice(neg,size=30,replace=False));labels.extend(range(len(index),len(index)+30))
        z=F.normalize(proj(torch.from_numpy(x[inds])),dim=1);label=torch.tensor(labels);mask=~torch.eye(len(inds),dtype=torch.bool)
        logits=(z@z.T)/.1;logits=logits.masked_fill(~mask,-1e9);positive=(label[:,None]==label[None,:])&mask;valid=positive.any(1)
        logp=F.log_softmax(logits,dim=1);loss=-(logp*positive).sum(1)[valid].div(positive.sum(1)[valid]).mean()
        opt.zero_grad();loss.backward();opt.step()
    proj.eval()
    with torch.inference_mode():xx,cc,dd=[F.normalize(proj(torch.from_numpy(v)),dim=1).numpy() for v in (x,c,d)]
    out(dict(event='intent_contrastive_fit',steps=300,parameters=sum(p.numel() for p in proj.parameters()),train_seconds=time.monotonic()-start,body_frozen=True))
    compare('contrastive_projection',xx,cc,dd)
    compare('combined_e5_projection',np.c_[x,xx],np.c_[c,cc],np.c_[d,dd])
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
