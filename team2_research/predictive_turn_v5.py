"""Predictive turn V5. Correct at-risk set: all causally observable silent
landmarks, including no future event. Weak transcript intervals, no live endpoint
or intention gold. Speaker-connected groups, no personal content in logs.
"""
import argparse,pathlib,collections,hashlib,json,time
import numpy as np
from huggingface_hub import HfApi
from voice_real_pilot import out,license_is
from streaming_zipformer_queue import verify_file
from reliability_v5 import upper,select_threshold,audit
def run(work):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    api=HfApi(token=False);repo='datahiveai/en-us-conversations-sample';m=api.dataset_info(repo,files_metadata=True)
    assert license_is(m.card_data.license,'cc-by-4.0') and not m.gated
    p=verify_file(api,repo,m,'preview/metadata.jsonl',work,'dataset')
    rows=[];parents={}
    def root(s):
        parents.setdefault(s,s)
        while parents[s]!=s:s=parents[s]
        return s
    for line in p.read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line);speakers=r['speakers'];assert len(speakers)==2 and {int(s['channel']) for s in speakers}=={0,1}
        ids=[str(s['speaker_id']) for s in speakers];assert ids[0]!=ids[1]
        parents[root(ids[0])]=root(ids[1]);rows.append((r,ids))
    components=collections.defaultdict(list)
    for r,ids in rows:components[root(ids[0])].append(r)
    sets={s:[] for s in ('fit','cal','dev')}
    for g,v in sorted(components.items(),key=lambda kv:(-len(kv[1]),hashlib.sha256(kv[0].encode()).hexdigest())):
        s=min(sets,key=lambda s:sum(len(x[1]) for x in sets[s])/({'fit':.6,'cal':.2,'dev':.2}[s]));sets[s].append((g,v))
    assert all(sets.values())
    def examples(items,horizon):
        results=[];stats=collections.Counter()
        for group,calls in items:
            for r in calls:
                duration=float(r['duration_seconds']);tr=sorted((float(v['start']),float(v['end']),int(v['channel'])) for v in r['transcript'] if int(v['channel']) in (0,1) and 0<=float(v['start'])<float(v['end'])<=duration+.1)
                if {v[2] for v in tr}!={0,1}:stats['single_channel_skipped']+=1;continue
                starts=np.array([v[0] for v in tr]);ends=np.array([v[1] for v in tr]);chs=np.array([v[2] for v in tr])
                # landmarks on time grid, NOT conditioned on next speaker or future silence.
                for t in np.arange(.5,duration-horizon,.5):
                    if np.any((starts<=t)&(ends>t)):continue
                    past=np.flatnonzero(ends<=t)
                    if not len(past):continue
                    latest=past[np.argmax(ends[past])];ch=chs[latest];pause=t-ends[latest]
                    if pause>5:continue
                    f=np.flatnonzero((starts>t)&(starts<=t+horizon))
                    if len(f):
                        nxt=f[np.argmin(starts[f])];label=int(chs[nxt]!=ch)
                        if np.any((starts[f]<=starts[nxt]+.05)&(chs[f]!=chs[nxt])):label=2
                    else:label=2
                    def since(k):return min(10.,t-max([ends[j] for j in past if chs[j]==k],default=t-10.))
                    def activity(k,w):
                        ix=past[chs[past]==k];return min(w,float(np.maximum(0,ends[ix]-np.maximum(t-w,starts[ix])).sum()))
                    feat=[pause,min(10.,ends[latest]-starts[latest]),since(1-ch),activity(ch,2),activity(1-ch,2),activity(ch,5),activity(1-ch,5)]
                    results.append((feat,label,group));stats[str(label)]+=1
        return results,dict(stats)
    for horizon in (1.5,3.0):
        result={s:examples(v,horizon) for s,v in sets.items()};data={s:v[0] for s,v in result.items()}
        out(dict(event='predictive_turn_v5_coverage',horizon_s=horizon,components={s:len(v) for s,v in sets.items()},class_counts={s:v[1] for s,v in result.items()},source_revision=m.sha))
        if not all(len(v)>=40 and {r[1] for r in v}=={0,1,2} for v in data.values()):
            out(dict(experiment='predictive_turn_v5',horizon_s=horizon,status='BLOCKED_CLASS_COVERAGE',release_eligible=False));continue
        def pack(v):return np.array([r[0] for r in v]),np.array([r[1] for r in v]),np.array([r[2] for r in v])
        x,y,g=pack(data['fit']);c,cy,cg=pack(data['cal']);d,dy,dg=pack(data['dev'])
        assert not set(g)&set(cg) and not set(g)&set(dg) and not set(cg)&set(dg)
        def report(label,cp,dp):
            # Action is predicted transfer to other speaker only; no-event/tie or resume are HOLD.
            def measures(y,p,t):
                a=p>=t;n=int(a.sum());bad=int((a&(y!=1)).sum());positive=int((y==1).sum())
                return dict(actions=n,incorrect_actions=bad,precision=(n-bad)/n if n else None,recall=(n-bad)/positive,incorrect_action_fraction=bad/n if n else None)
            grid=np.r_[np.arange(.4,.991,.025),1.01]
            opts=[(float(t),measures(cy,cp,t)) for t in grid];ok=[(t,r) for t,r in opts if r['actions']>=10 and (r['incorrect_action_fraction'] or 0)<=.02]
            t,r=max(ok,key=lambda z:z[1]['recall']) if ok else (1.01,measures(cy,cp,1.01))
            # Formal grouped risk gate (not a row-wise false early-cut claim).
            sel=select_threshold((cy==1).astype(int),np.ones(len(cy),int),cp,grid,risk=.02,groups=cg,min_accepted=10)
            aud=audit((dy==1).astype(int),np.ones(len(dy),int),dp,sel['threshold'],groups=dg,risk=.02,min_coverage=.2)
            out(dict(experiment='predictive_turn_v5',model=label,horizon_s=horizon,point_threshold=t,point_gate=bool(ok),cal=r,dev=measures(dy,dp,t),group_risk=sel,group_audit=aud,scope='annotated silent landmarks, next-speaker proxy; no live early-cut gold',release_eligible=False))
        report('pause_baseline',np.minimum(c[:,0]/3,1),np.minimum(d[:,0]/3,1))
        for name,model in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,class_weight='balanced',random_state=762))),('gradient',HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=762))]:
            model.fit(x,y);idx=list(model.classes_).index(1);report(name,model.predict_proba(c)[:,idx],model.predict_proba(d)[:,idx])
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
