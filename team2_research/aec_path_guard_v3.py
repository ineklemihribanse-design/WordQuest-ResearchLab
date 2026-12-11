"""Causal path-change alarm and sticky bypass. Synthetic echo only.
Calibrate on separate speakers; no real device or approved quality claim."""
import collections,json,pathlib,tempfile
import numpy as np
from scipy.signal import lfilter,correlate
from aec_linear_preserve_v2 import calibrated_linear,power,metrics
from stream_scale import stream,decode,partition
def trace(r,z):
    out=[];w=1600;hop=320;maxlag=2560
    for end in range(16000+hop,len(z)+1,hop):
        a=z[end-w:end].astype('float64');b=r[end-w-maxlag:end].astype('float64')
        a-=a.mean();b-=b.mean()
        norm=np.linalg.norm(a)
        if norm<1e-6 or power(b)<1e-8:out.append(0.);continue
        c=correlate(b,a,mode='valid',method='fft')
        n=np.sqrt(np.maximum(0,np.convolve(b*b,np.ones(w),mode='valid')))
        out.append(float(np.max(np.abs(c)/(n*norm+1e-8))))
    return out
def alarm(p,t,h):
    count=0
    for i,v in enumerate(p):
        count=count+1 if v>=t else 0
        if count>=h:return 16000+(i+1)*320
    return None
def score(rows,t,h):
    false=miss=late=changed=0;delays=[]
    for row in rows:
        k=alarm(row[0],t,h);at=row[1]
        if at is None:false+=k is not None;continue
        changed+=1
        if k is None or k<at:
            miss+=1;false+=k is not None;continue
        d=(k-at)/16;delays.append(d);late+=d>300
    return dict(cases=len(rows),changed=changed,false_alarms=int(false),false_rate=false/max(1,len(rows)),recall=(changed-miss)/max(1,changed),timely300=(changed-miss-late)/max(1,changed),p95_ms=float(np.percentile(delays,95)) if delays else None)
def run(work):
    groups={k:collections.defaultdict(list) for k in ('cal','dev')};seen=set()
    for _,pq in stream(work,5):
        for b in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for row in b.to_pylist():
                sid=str(row['speaker_id']);p=partition(sid)
                if p not in groups or len(groups[p].get(sid,[]))>=2 or sum(map(len,groups[p].values()))>=12:continue
                v=decode(row)
                if v is None:continue
                x,h=v
                if h in seen or len(x)<48000:continue
                seen.add(h);groups[p][sid].append(x[:64000].astype('float32'))
        if all(sum(map(len,g.values()))>=12 for g in groups.values()):break
    assert all(len(g)>=4 for g in groups.values())
    data={}
    for split,g in groups.items():
        pool=[(s,x) for s,vs in sorted(g.items()) for x in vs];rows=[]
        rng=np.random.default_rng(762 if split=='cal' else 763)
        for i,(sid,x) in enumerate(pool):
            far=next(pool[j%len(pool)][1] for j in range(i+1,i+len(pool)) if pool[j%len(pool)][0]!=sid)
            n=min(len(x),len(far))//320*320;f=far[:n].copy();target=x[:n].copy();target[:16000]=0
            for delay in (30,110):
                h=np.zeros(delay*16+641);h[delay*16]=.65;h[delay*16+160]=.2;h[delay*16+480]=.12
                h[delay*16+1:]+=rng.normal(0,.002,len(h)-delay*16-1)
                echo=lfilter(h,[1],f).astype('float32')
                for ser in (-5,5):
                    gain=np.sqrt(power(target[16000:])/power(echo[16000:]))*10**(-ser/20)
                    r=f*gain;e=echo*gain;e=e+.035*np.tanh(3*e)**3
                    noise=rng.normal(0,.001,n).astype('float32')
                    for changed in (False,True):
                        ec=e.copy();at=(n//2)//320*320
                        if changed:
                            hh=np.roll(h,80)*.75;hh[:80]=0
                            ec[at:]=lfilter(hh,[1],r).astype('float32')[at:]
                        m=target+ec+noise;scale=max(1.,float(np.max(abs(m)))/.95,float(np.max(abs(r)))/.95)
                        mm=m/scale;rr=r/scale;tt=target/scale
                        z,info=calibrated_linear(rr,mm)
                        rows.append((trace(rr,z),at if changed else None,info['calibration_accepted'],tt,mm,z))
        data[split]=rows
    cal=[r for r in data['cal'] if r[2]];dev=[r for r in data['dev'] if r[2]]
    assert cal and dev
    grid=[(t,h,score(cal,t,h)) for t in np.arange(.2,.95,.05) for h in (1,2,3,4,5)]
    def gate(d):return d['false_rate']<=.02 and d['recall']>=.95 and d['timely300']>=.8
    good=[z for z in grid if gate(z[2])]
    t,h,c=max(good or grid,key=lambda z:(z[2]['false_rate']<=.02,z[2]['timely300'],-z[2]['false_rate'],z[2]['recall']))
    d=score(dev,t,h)
    for split,rows in data.items():
        for changed in (False,True):
            sel=[r for r in rows if (r[1] is not None)==changed];values=[]
            for p,at,ok,target,m,z in sel:
                k=alarm(p,t,h) if ok else 16000
                y=z.copy()
                if k is not None:y[k:]=m[k:]
                values.append([metrics(target[16000:],v[16000:])['zero']['si_sdr_db'] for v in (m,z,y)])
            print(json.dumps(dict(event='path_guard_fidelity',split=split,changed=changed,cases=len(sel),median_si_sdr_db=dict(zip(('raw','frozen','guarded'),np.median(values,axis=0).tolist())))),flush=True)
    print(json.dumps(dict(experiment='aec_path_guard_v3',threshold=float(t),hold=h,cal=c,dev=d,cal_coverage=len(cal)/len(data['cal']),dev_coverage=len(dev)/len(data['dev']),quality_gate=bool(good and gate(d)),release_eligible=False,scope='simulated diffuse/noisy echo; speaker-separated calibration/dev, sticky raw bypass, no automatic calibration or physical evidence'),allow_nan=False),flush=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
