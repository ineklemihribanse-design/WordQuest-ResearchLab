"""Paired native AEC3 preservation diagnostic on public native-read speech.
Offline known targets only for evaluation, never runtime quality evidence.
Nonlinear paired difference is not isolated near-end speech. No raw exports."""
import collections,json,os,pathlib,subprocess,tempfile
import numpy as np
from scipy.signal import lfilter,correlate,correlation_lags
from stream_scale import stream,decode,partition
def power(x):return float(np.mean(x*x))+1e-12
def aec(far,mic):
    raw=np.concatenate([far,mic]).astype('<f4').tobytes()
    p=subprocess.run([os.environ['AEC3_BIN']],input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=30)
    z=np.frombuffer(p.stdout,dtype='<f4')
    assert z.shape==mic.shape and np.isfinite(z).all()
    return z
def metrics(target,z):
    # Fixed middle span for zero and best-lag measurements, avoid edge padding.
    # Lag is an offline diagnostic using true target, not a live alignment input.
    cap=1600
    c=correlate(z,target,mode='full',method='fft');lags=correlation_lags(len(z),len(target))
    keep=np.abs(lags)<=cap
    lag=int(lags[keep][np.argmax(c[keep])])
    t=target[cap:-cap]
    def measure(v):
        gain=float(np.dot(t,v)/max(float(np.dot(t,t)),1e-12))
        return dict(projected_gain_db=float(20*np.log10(max(abs(gain),1e-8))),
                    si_sdr_db=float(10*np.log10(power(gain*t)/power(v-gain*t))))
    return dict(lag_samples=lag,zero=measure(z[cap:-cap]),aligned=measure(z[cap+lag:len(z)-cap+lag]))
def run(work):
    groups=collections.defaultdict(list);seen=set()
    for _,pq in stream(work,5):
        for b in pq.iter_batches(batch_size=8,columns=['audio','speaker_id','id']):
            for row in b.to_pylist():
                sid=str(row['speaker_id'])
                if partition(sid)!='dev' or len(groups.get(sid,[]))>=2 or sum(map(len,groups.values()))>=12:continue
                v=decode(row)
                if v is None:continue
                x,h=v
                if h in seen or len(x)<48000:continue
                seen.add(h);groups[sid].append(x[:64000].astype('float32'))
        if sum(map(len,groups.values()))>=12:break
    pool=[(s,x) for s,vs in sorted(groups.items()) for x in vs]
    assert len(pool)>=8 and len(groups)>=4
    stats=collections.defaultdict(list)
    for i,(sid,near) in enumerate(pool):
        far=next(pool[j%len(pool)][1] for j in range(i+1,i+len(pool)) if pool[j%len(pool)][0]!=sid)
        n=min(len(near),len(far))//160*160
        for delay in (30,110):
            h=np.zeros(delay*16+481);h[delay*16]=.65;h[delay*16+160]=.2;h[-1]=.12
            f=far[:n].copy();echo=lfilter(h,[1],f).astype('float32')
            # First second echo only, then near-end speaks. Full paired replay.
            target=near[:n].copy();target[:16000]=0
            for ser in (-5,5):
                g=np.sqrt(power(target[16000:])/power(echo[16000:]))*10**(-ser/20)
                e=echo*g;render=f*g
                scale=max(1.,float(np.max(abs(target+e)))/.95,float(np.max(abs(render)))/.95,float(np.max(abs(e)))/.95)
                t=target/scale;e=e/scale;render=render/scale
                # Identical render, independent reset; difference captures
                # nonlinear response to adding target, not pure speech.
                clean=aec(render,t+e);echo_only=aec(render,e)
                diff=clean-echo_only
                for name,z in [('mixed',t+e),('aec3',clean),('paired_difference',diff)]:
                    q=metrics(t[16000:],z[16000:])
                    stats[delay,ser,name].append(q)
                stats[delay,ser,'echo_only_attenuation'].append(10*np.log10(power(e[16000:])/power(echo_only[16000:])))
    for (delay,ser,name),rows in sorted(stats.items()):
        if name=='echo_only_attenuation':v=dict(echo_attenuation_db=float(np.median(rows)))
        else:
            v=dict(median_lag_samples=float(np.median([x['lag_samples'] for x in rows])),
                   p95_abs_lag_samples=float(np.percentile([abs(x['lag_samples']) for x in rows],95)),
                   zero_si_sdr_db=float(np.median([x['zero']['si_sdr_db'] for x in rows])),
                   aligned_si_sdr_db=float(np.median([x['aligned']['si_sdr_db'] for x in rows])),
                   aligned_projected_gain_db=float(np.median([x['aligned']['projected_gain_db'] for x in rows])))
        print(json.dumps(dict(experiment='team2_aec_preservation_diagnostic_v1',delay_ms=delay,ser_db=ser,path=name,records=len(rows),speakers=len(groups),**v,release_eligible=False,scope='public native read speech, simulated echo, offline target alignment; paired difference nonlinear, not physical AEC or quality gate'),allow_nan=False),flush=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
