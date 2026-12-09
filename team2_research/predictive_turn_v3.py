"""Predictive turn benchmark from consented public DataHive sample metadata.
Annotated past activity is an oracle input, not online VAD. Machine transcript
timestamps are weak turn evidence, no interruption-intention or learner labels.
No raw utterances, identifiers or timestamps logged.
"""
import argparse,pathlib,json,collections,hashlib,time,math
import numpy as np
from voice_real_pilot import out,license_is,counts
from streaming_zipformer_queue import verify_file
def run(work):
    from huggingface_hub import HfApi
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    api=HfApi(token=False);repo='datahiveai/en-us-conversations-sample'
    m=api.dataset_info(repo,files_metadata=True);assert license_is(m.card_data.license,'cc-by-4.0') and not m.gated
    p=verify_file(api,repo,m,'preview/metadata.jsonl',work,'dataset')
    rows=[];parent={}
    def root(a):
        parent.setdefault(a,a)
        while parent[a]!=a:a=parent[a]
        return a
    for line in p.read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line);sp=r['speakers'];assert len(sp)==2
        ids=[str(v['speaker_id']) for v in sp];assert all(ids) and ids[0]!=ids[1]
        parent[root(ids[0])]=root(ids[1]);rows.append((r,ids))
    groups=collections.defaultdict(list)
    for r,ids in rows:groups[root(ids[0])].append((r,ids))
    # Split whole connected speaker components; deterministic balanced allocation.
    ordered=sorted(groups.values(),key=lambda g:(-len(g),hashlib.sha256(g[0][1][0].encode()).hexdigest()))
    assert len(ordered)>=3,'not enough independent speaker groups'
    sets={s:[] for s in ('fit','cal','dev')}
    for i,g in enumerate(ordered):
        s=min(sets,key=lambda s:len(sets[s])/({'fit':.6,'cal':.2,'dev':.2}[s]))
        sets[s].extend(g)
    speakers={s:{sid for _,ids in v for sid in ids} for s,v in sets.items()}
    assert not any(speakers[a]&speakers[b] for a,b in [('fit','cal'),('fit','dev'),('cal','dev')])
    def examples(items):
        result=[]
        for r,ids in items:
            tr=sorted([(float(v['start']),float(v['end']),int(v['channel'])) for v in r['transcript'] if int(v['channel']) in (0,1) and 0<=float(v['start'])<float(v['end'])],key=lambda v:v[0])
            for a,b,ch in tr:
                if b-a<.16:continue
                for pause in (.16,.32,.64):
                    t=b+pause
                    if t+1.5>float(r['duration_seconds']):continue
                    if any(x<t<y and (x,y,c)!=(a,b,ch) for x,y,c in tr):continue
                    if any(b<x<=t for x,y,c in tr):continue
                    future=[(x,c) for x,y,c in tr if t<x<=t+1.5]
                    if not future:continue
                    nxt,c=min(future)
                    past=[(x,y,k) for x,y,k in tr if y<=t]
                    def since(k):return min(10.,t-max((y for x,y,c in past if c==k),default=t-10.))
                    def activity(k,w):return min(w,sum(max(0,min(t,y)-max(t-w,x)) for x,y,c in past if c==k))
                    feat=[pause,min(b-a,10.),since(1-ch),activity(ch,2),activity(1-ch,2),activity(ch,5),activity(1-ch,5),sum(c==ch and t-5<y<=t for x,y,c in past),sum(c!=ch and t-5<y<=t for x,y,c in past)]
                    result.append((feat,int(c!=ch),nxt-t))
        return result
    data={s:examples(v) for s,v in sets.items()}
    out(dict(event='predictive_turn_coverage',revision=m.sha,calls={s:len(v) for s,v in sets.items()},speakers={s:len(v) for s,v in speakers.items()},candidates={s:len(v) for s,v in data.items()},scope='natural conversations, weak transcript times, annotated past activity'))
    assert all(len(v)>=40 and len({r[1] for r in v})==2 for v in data.values())
    def xy(rows):return np.array([r[0] for r in rows]),np.array([r[1] for r in rows])
    x,y=xy(data['fit']);c,d=xy(data['cal']);e,f=xy(data['dev'])
    for pause in (.16,.32,.64):
        out(dict(experiment='predictive_pause_baseline',pause_s=pause,dev=counts(f,e[:,0]>=pause)))
    for name,m in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=762))]:
        start=time.monotonic();m.fit(x,y);elapsed=time.monotonic()-start
        cp=m.predict_proba(c)[:,1];ep=m.predict_proba(e)[:,1]
        opts=[(float(t),counts(d,cp>=t)) for t in np.r_[np.arange(.3,.991,.01),1.01]]
        ok=[(t,r) for t,r in opts if r['far']<=.02 and r['tp']>=10]
        t,r=max(ok or opts,key=lambda z:(z[1]['f1'] or 0))
        out(dict(experiment='predictive_turn_'+name,fit=len(x),train_seconds=elapsed,threshold=t,cal_gate=bool(ok),cal=r,dev=counts(f,ep>=t),scope='next speaker proxy, not true endpoint or live interruption intent'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
