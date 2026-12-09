"""Team2 real text training: public CLINC150 OOS supervision + MASSIVE multilingual transfer.
No private data; source partitions retained, normalized exact duplicates excluded.
All metrics development only. No learner intent acceptance.
"""
import argparse,collections,hashlib,json,math,pathlib,time,os,unittest
import numpy as np
from voice_real_pilot import download,digest,license_is,out,tokens
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
import joblib
def features():
    return FeatureUnion([('word',HashingVectorizer(n_features=2**17,ngram_range=(1,2),alternate_sign=False)),('char',HashingVectorizer(n_features=2**17,analyzer='char_wb',ngram_range=(3,5),alternate_sign=False))])
def dedup(rows,seen):
    result=[]
    for x,y in rows:
        import unicodedata,re
        n=' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',x).casefold(),flags=re.UNICODE))
        # Preserve non-Latin utterances rather than collapsing their text to empty.
        if not n:n=' '.join(x.casefold().split())
        if not n or n in seen:continue
        seen.add(n);result.append((x,y))
    return result
def evaluate(m,v,rows,threshold):
    known=correct=accepted=tp=fp=unknown=unknown_accept=0;ys=[];pred=[]
    for i in range(0,len(rows),256):
        x,y=zip(*rows[i:i+256]);y=np.array(y);p=m.predict_proba(v.transform(x));best=m.classes_[p.argmax(1)]
        accept=(p.max(1)>=threshold)&(best!='oos');k=y!='oos';c=best==y
        known+=int(k.sum());unknown+=int((~k).sum());tp+=int((accept&k&c).sum());fp+=int((accept&~(k&c)).sum());unknown_accept+=int((accept&~k).sum());accepted+=int(accept.sum());ys.extend(y[k]);pred.extend(best[k])
    return dict(known=known,unknown=unknown,tp=tp,fp=fp,fn=known-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/known if known else None,oos_false_accept=unknown_accept/unknown if unknown else None,coverage=accepted/len(rows),macro_f1=float(f1_score(ys,pred,average='macro',zero_division=0)))
def train(work,name,fit,cal,dev,stages):
    v=features();classes=np.array(sorted({y for _,y in fit}));m=SGDClassifier(loss='log_loss',alpha=.00001,random_state=762,average=True)
    rng=np.random.default_rng(762);order=rng.permutation(len(fit));done=0
    for cap in sorted(set(min(s,len(fit)) for s in stages)):
        start=time.monotonic()
        for j in range(done,cap,256):
            x,y=zip(*(fit[k] for k in order[j:min(j+256,cap)]));m.partial_fit(v.transform(x),y,classes=classes)
        done=cap
        tmp=work/(name+'.tmp');joblib.dump({'model':m,'done':done},tmp);os.replace(tmp,work/(name+'.joblib'))
        candidates=[(t,evaluate(m,v,cal,t)) for t in (.2,.35,.5,.65,.8,.9,.95)]
        good=[(t,r) for t,r in candidates if (r['precision'] or 0)>=.95 and (r['oos_false_accept'] is None or r['oos_false_accept']<=.02) and r['tp']>=20]
        t,r=max(good,key=lambda z:z[1]['recall']) if good else max(candidates,key=lambda z:((z[1]['precision'] or 0),z[1]['recall'] or 0))
        out(dict(experiment=name,fit_records=cap,train_seconds=time.monotonic()-start,classes=len(classes),cal_gate=bool(good),threshold=t,cal=r,dev=evaluate(m,v,dev,t),scope='generic intent; publisher splits used for development, not learner acceptance'))
def clinc(work):
    root='https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/'
    p=work/'license';download(root+'LICENSE',p)
    if '3.0' not in p.read_text():raise ValueError('license')
    p=work/'clinc.json';h=download(root+'data/data_full.json',p);data=json.loads(p.read_text());seen=set()
    fit=dedup(data['train']+data['oos_train'],seen);cal=dedup(data['val']+data['oos_val'],seen);dev=dedup(data['test']+data['oos_test'],seen)
    out(dict(experiment='clinc_oos_coverage',fit=len(fit),cal=len(cal),dev=len(dev),fit_oos=sum(y=='oos' for _,y in fit),sha256=h))
    train(work,'clinc_oos_incremental',fit,cal,dev,(2048,8192,len(fit)))
def massive(work):
    # Official HF main contains a dataset script, not parquet data. Read the
    # publisher's v1.1 tar stream directly without executing remote code.
    import tarfile,urllib.request,re,yaml
    from huggingface_hub import HfApi,hf_hub_download
    repo='AmazonScience/massive';info=HfApi(token=False).dataset_info(repo,revision='main',files_metadata=True);rev=info.sha
    assert re.fullmatch('[0-9a-f]{40}',rev or ''),'invalid revision'
    card=pathlib.Path(hf_hub_download(repo,'README.md',repo_type='dataset',revision=rev,token=False,cache_dir=work)).read_text()
    front=card.split('---',2);assert len(front)==3
    assert license_is(yaml.safe_load(front[1]).get('license'),'cc-by-4.0'),'unapproved source license'
    url='https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz'
    script=pathlib.Path(hf_hub_download(repo,'massive.py',repo_type='dataset',revision=rev,token=False,cache_dir=work)).read_text()
    assert url in script,'upstream archive changed'
    archive=work/'massive-1.1.tar.gz';h=hashlib.sha256();total=0
    with urllib.request.urlopen(url,timeout=90) as response,open(archive,'wb') as dest:
        while True:
            b=response.read(1048576)
            if not b:break
            total+=len(b);assert total<=512*1024*1024,'archive size budget'
            dest.write(b);h.update(b)
    out(dict(event='massive_preflight',revision=rev,license='CC BY 4.0',archive_version='1.1',archive_sha256=h.hexdigest(),archive_bytes=total,integrity='observed hash; no publisher checksum claimed'))
    langs={'en-US','de-DE','tr-TR'};found=set()
    groups={s:[] for s in ('train','validation','test')};seen_ids={}
    with tarfile.open(archive,'r|gz') as tf:
        for member in tf:
            name=pathlib.PurePosixPath(member.name)
            lang=name.stem
            if not member.isfile() or name.suffix!='.jsonl' or lang not in langs:continue
            assert lang not in found and member.size<=64*1024*1024,'duplicate or oversized locale'
            found.add(lang)
            with tf.extractfile(member) as stream:
                for line in stream:
                    if not line.strip():continue
                    assert len(line)<=1048576
                    row=json.loads(line);assert row['locale']==lang
                    split={'train':'train','dev':'validation','test':'test'}[row['partition']]
                    ident=str(row['id']);old=seen_ids.setdefault(ident,split)
                    if old!=split:raise ValueError('translation group leakage')
                    assert isinstance(row['utt'],str) and isinstance(row['intent'],str)
                    groups[split].append((row['utt'],row['intent']))
    assert found==langs,'missing locales'
    archive.unlink()
    seen=set()
    for split in ('train','validation','test'):groups[split]=dedup(groups[split],seen)
    assert all(len(v)>1000 for v in groups.values())
    out(dict(experiment='massive_coverage',revision=rev,locales=sorted(langs),fit=len(groups['train']),cal=len(groups['validation']),dev=len(groups['test']),translation_group_guard=True))
    train(work,'massive_incremental',groups['train'],groups['validation'],groups['test'],(4096,16384,len(groups['train'])))
class Test(unittest.TestCase):
    def test_dedup(self):
        s=set();self.assertEqual(len(dedup([('Hello','a'),('hello','b')],s)),1);self.assertEqual(dedup([('HELLO','a')],s),[])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--track',choices=['clinc','massive','both'],default='both');a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if not unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Test)).wasSuccessful():raise SystemExit(1)
    errors=0
    for name,fn in [('clinc',clinc),('massive',massive)]:
        if a.track not in ('both',name):continue
        try:fn(a.work)
        except Exception as e:out(dict(experiment=name,status='FAILED',error_type=type(e).__name__,detail=str(e)[:300]));errors+=1
    out(dict(status='COMPLETE' if not errors else 'PARTIAL_FAILURE',release_eligible=False))
    raise SystemExit(bool(errors))
