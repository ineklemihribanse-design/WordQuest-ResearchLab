"""SetFit-style full encoder contrastive pair training with near-domain negatives.
Not the SetFit package: actual E5 encoder parameters updated on CPU, bounded steps.
Authored phrases and banking OOS; reused dev families; not human learner gold.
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
    # Add report/mention (not action) examples only to fit. No dev text is used.
    for k,v in FAMILIES.items():
        for lang,phrases in [('en',v[:3]),('tr',TR[k][:3])]:
            for j,p in enumerate(phrases):
                t=('My friend said "'+p+'"; I am only reporting what happened.' if lang=='en' else 'Arkadaşım "'+p+'" dedi; ben yalnızca olanı anlatıyorum.')
                add('fit',t,'oos','near','mention/'+k+'/'+lang+'/'+str(j))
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
        out(dict(experiment='intent_v6_'+name,threshold=t,cal_gate=bool(ok),cal=r,dev=report,dev_ece=ece((m.classes_[dp.argmax(1)]==dy).astype(int),dp.max(1)),quality_gate_pass=bool(ok and (report['precision'] or 0)>=.98 and report['recall']>=.85 and report['oos_false_accept']<=.02),release_eligible=False,scope='authored dev; row bounds diagnostic only'))
    compare('frozen_e5',x,c,d)
    index={k:np.flatnonzero(y==k) for k in sorted(set(y)-{'oos'})};rng=np.random.default_rng(762)
    negatives=np.flatnonzero(y=='oos');near=np.array([i for i,r in enumerate(data['fit']) if r[1]=='oos' and r[2]=='near'])
    assert len(near)>=30
    # Construct positive pairs from distinct original families, not mere suffix variants.
    keys=list(index);pairs=[]
    for step in range(120):
        for k in rng.choice(keys,4,replace=False):
            a=int(rng.choice(index[k]));eligible=[int(b) for b in index[k] if data['fit'][int(b)][3]!=data['fit'][a][3]]
            assert eligible
            b=int(rng.choice(eligible));pairs.append((a,b,1.))
            # sample semantically close other class using baseline embeddings
            pool=np.flatnonzero(y!=k);similarity=x[pool]@x[a]
            hard=pool[np.argsort(similarity)[-12:]]
            pairs.append((a,int(rng.choice(hard)),0.))
            pairs.append((a,int(rng.choice(near if step%2==0 else negatives)),0.))
    body.train();opt=torch.optim.AdamW(body.parameters(),lr=1e-5,weight_decay=.01)
    start=time.monotonic();losses=[];before=next(body.parameters()).detach().clone()
    def embed(texts):
        b=tok(['query: '+t for t in texts],padding=True,truncation=True,max_length=64,return_tensors='pt')
        z=body(**b).last_hidden_state;w=b.attention_mask.unsqueeze(-1)
        return F.normalize((z*w).sum(1)/w.sum(1).clamp(min=1),dim=1)
    rng.shuffle(pairs)
    for step in range(120):
        batch=pairs[step*12:step*12+12];assert len(batch)==12
        a,b,label=zip(*batch)
        z=embed([data['fit'][i][0] for i in a]+[data['fit'][i][0] for i in b])
        sim=(z[:len(a)]*z[len(a):]).sum(1)
        target=torch.tensor(label,dtype=sim.dtype)
        # Margin loss: keep negative cosine below 0.35, positives close to 1.
        loss=(target*(1-sim).square()+(1-target)*F.relu(sim-.35).square()).mean()
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(body.parameters(),1.0);opt.step()
        losses.append(float(loss.detach()))
        if step%30==29:out(dict(event='encoder_training_checkpoint',steps=step+1,mean_loss=float(np.mean(losses[-30:]))))
    assert not torch.equal(before,next(body.parameters()).detach()),'encoder was not updated'
    body.eval();xx,cc,dd=[encode(data[s]) for s in ('fit','cal','dev')]
    out(dict(event='intent_v6_encoder_fit',steps=120,pairs=len(pairs),parameters=sum(p.numel() for p in body.parameters() if p.requires_grad),train_seconds=time.monotonic()-start,body_frozen=False,scope='SetFit-style pair objective, not package implementation'))
    compare('full_encoder',xx,cc,dd)
    compare('frozen_plus_finetuned',np.c_[x,xx],np.c_[c,cc],np.c_[d,dd])
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
