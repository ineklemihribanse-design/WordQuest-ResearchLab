"""VAP-inspired future activity projection on real conversation time labels.
This is an original small GRU, NOT pretrained VAP. Past oracle activity from
machine transcript intervals, not live acoustic input; future only targets.
Speaker-connected disjoint splits. No row text, identities or timestamps emitted.
"""
import argparse,pathlib,json,hashlib,collections,time
import numpy as np
from huggingface_hub import HfApi
from voice_real_pilot import out,license_is
from streaming_zipformer_queue import verify_file
from reliability_v5 import select_threshold,audit,ece
def run(work):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.manual_seed(762)
    api=HfApi(token=False);repo='datahiveai/en-us-conversations-sample';m=api.dataset_info(repo,files_metadata=True);assert license_is(m.card_data.license,'cc-by-4.0') and not m.gated
    p=verify_file(api,repo,m,'preview/metadata.jsonl',work,'dataset')
    parents={};rows=[]
    def root(k):
        parents.setdefault(k,k)
        while parents[k]!=k:k=parents[k]
        return k
    for line in p.read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line);ids=[str(v['speaker_id']) for v in r['speakers']];assert len(ids)==2 and ids[0]!=ids[1]
        parents[root(ids[0])]=root(ids[1]);rows.append((r,ids))
    groups=collections.defaultdict(list)
    for r,ids in rows:groups[root(ids[0])].append(r)
    sets={s:[] for s in ('fit','cal','dev')}
    for g,v in sorted(groups.items(),key=lambda kv:(-len(kv[1]),hashlib.sha256(kv[0].encode()).hexdigest())):
        s=min(sets,key=lambda s:sum(len(x[1]) for x in sets[s])/({'fit':.6,'cal':.2,'dev':.2}[s]));sets[s].append((g,v))
    assert all(sets.values())
    data={s:[] for s in sets}
    # 100 ms grid, 4s past, 2s future, landmarks every 500ms.
    for s,items in sets.items():
        for gid,calls in items:
            for r in calls:
                duration=float(r['duration_seconds']);n=int(duration*10)
                tr=[(float(v['start']),float(v['end']),int(v['channel'])) for v in r['transcript'] if int(v['channel']) in (0,1) and 0<=float(v['start'])<float(v['end'])<=duration+.1]
                if {v[2] for v in tr}!={0,1}:continue
                t=(np.arange(n)+.5)/10;activity=np.zeros((n,2),dtype='float32')
                for a,b,c in tr:activity[(t>=a)&(t<b),c]=1
                for i in range(40,n-20,5):
                    past=activity[i-40:i];future=activity[i:i+20]
                    if past[-1].any():continue
                    nonempty=np.flatnonzero(past.any(axis=1))
                    if not len(nonempty):continue
                    last=past[nonempty[-1]]
                    if last.sum()!=1:continue
                    ch=int(last.argmax());past=past[:,[ch,1-ch]];future=future[:,[ch,1-ch]]
                    active=np.flatnonzero(future.any(axis=1))
                    label=2 if not len(active) or future[active[0]].sum()!=1 else int(future[active[0]].argmax())
                    target=future.reshape(4,5,2).max(axis=1).reshape(-1)
                    data[s].append((past.copy(),target,label,gid))
    out(dict(event='turn_projection_coverage',records={s:len(v) for s,v in data.items()},components={s:len(v) for s,v in sets.items()},classes={s:dict(collections.Counter(str(r[2]) for r in v)) for s,v in data.items()},revision=m.sha,scope='weak timestamp labels; not actual interruption intention'))
    if not all(len(v)>=40 and {r[2] for r in v}=={0,1,2} for v in data.values()):
        out(dict(status='BLOCKED_CLASS_COVERAGE',release_eligible=False));return
    def pack(s):
        v=data[s];return torch.from_numpy(np.stack([r[0] for r in v])),torch.from_numpy(np.stack([r[1] for r in v])),torch.tensor([r[2] for r in v]),np.array([r[3] for r in v])
    x,y,z,g=pack('fit');c,cy,cz,cg=pack('cal');d,dy,dz,dg=pack('dev')
    assert not set(g)&set(cg) and not set(g)&set(dg) and not set(cg)&set(dg)
    class GRU(nn.Module):
        def __init__(self,size):
            super().__init__();self.r=nn.GRU(2,size,batch_first=True);self.future=nn.Linear(size,8);self.speaker=nn.Linear(size,3)
        def forward(self,x):
            _,h=self.r(x);h=h[-1];return self.future(h),self.speaker(h)
    for size in (16,32):
        torch.manual_seed(762);model=GRU(size);opt=torch.optim.AdamW(model.parameters(),lr=.003);start=time.monotonic()
        for epoch in range(8):
            model.train()
            for ix in torch.randperm(len(x)).split(64):
                future,speaker=model(x[ix]);loss=F.binary_cross_entropy_with_logits(future,y[ix])+F.cross_entropy(speaker,z[ix])
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.inference_mode():
            cf,cs=model(c);df,ds=model(d);cp=cs.softmax(1)[:,1].numpy();dp=ds.softmax(1)[:,1].numpy()
        def metric(z,p,t):
            truth=z.numpy()==1;a=p>=t;n=int(a.sum());bad=int((a&~truth).sum());return dict(actions=n,precision=(n-bad)/n if n else None,recall=(n-bad)/int(truth.sum()),errors=bad)
        grid=np.r_[np.arange(.4,.991,.025),1.01]
        opts=[(float(t),metric(cz,cp,t)) for t in grid];good=[(t,r) for t,r in opts if r['actions']>=10 and (r['precision'] or 0)>=.98]
        t,r=max(good,key=lambda x:x[1]['recall']) if good else (1.01,metric(cz,cp,1.01))
        sel=select_threshold((cz.numpy()==1).astype(int),np.ones(len(cz),int),cp,grid,risk=.02,groups=cg,min_accepted=10)
        aud=audit((dz.numpy()==1).astype(int),np.ones(len(dz),int),dp,sel['threshold'],groups=dg,risk=.02,min_coverage=.2)
        out(dict(experiment='turn_v6_future_projection',gru_size=size,parameters=sum(p.numel() for p in model.parameters()),train_seconds=time.monotonic()-start,dev_future_activity_brier=float((df.sigmoid()-dy).square().mean()),dev_next_speaker_accuracy=float((ds.argmax(1)==dz).float().mean()),dev_transfer_ece=ece((dz.numpy()==1).astype(int),dp),threshold=t,cal_gate=bool(good),cal=r,dev=metric(dz,dp,t),group_risk=sel,group_audit=aud,scope='VAP-inspired activity projection from weak annotated past; no actual VAP checkpoint or live turn-taking claim',release_eligible=False))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
