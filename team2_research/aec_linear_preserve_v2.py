"""Matched causal calibrated linear echo subtraction vs native AEC3."""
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
def calibrated_linear(render,mic,cal_samples=16000):
    """Explicit far-only calibration. Fit a sparse causal echo path from
    the first 750 ms, validate on the remaining 250 ms, then freeze it.
    No target, oracle lag, SER or subsequent near-end signal in fitting."""
    if len(render)!=len(mic) or len(mic)<=cal_samples:raise ValueError('length')
    maxlag=2560;stop=12000
    f=render[:stop].astype('float64');y=mic[:stop].astype('float64')
    residual=y.copy();lags=[];coef=np.zeros(0)
    def column(x,d):
        return np.pad(x[:len(x)-d],(d,0)) if d else x.copy()
    for _ in range(12):
        c=correlate(residual,f,mode='full',method='fft')[len(f)-1:len(f)+maxlag]
        if lags:c[lags]=0
        d=int(np.argmax(np.abs(c)))
        if abs(c[d])<1e-8 or d in lags:break
        lags.append(d)
        X=np.column_stack([column(f,k) for k in lags])
        coef=np.linalg.solve(X.T@X+np.eye(len(lags))*1e-5,X.T@y)
        residual=y-X@coef
    h=np.zeros(maxlag+1)
    if lags:h[lags]=coef
    estimated=lfilter(h,[1],render).astype('float32')
    score=10*np.log10(power(mic[stop:cal_samples])/power((mic-estimated)[stop:cal_samples]))
    # An untrustworthy calibration cannot be used. No optimistic policy.
    accepted=bool(score>=12 and np.linalg.norm(h)<=4)
    return (mic-estimated if accepted else mic.copy()),dict(calibration_accepted=accepted,calibration_attenuation_db=float(score),taps=len(lags))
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
                # Also stress a path change after calibration. Frozen filter
                # cannot claim robustness to route movement.
                for changed in (False,True):
                    ec=e.copy()
                    if changed:
                        hh=np.zeros(delay*16+641);hh[delay*16+80]=.48;hh[delay*16+240]=.15;hh[-1]=.10
                        ec[n//2:]=(lfilter(hh,[1],render).astype('float32'))[n//2:]
                    mic=t+ec
                    # Common scale preserves calibration ratios and prevents
                    # native runner clipping in the changed path condition.
                    mscale=max(1.,float(np.max(abs(mic)))/.95,float(np.max(abs(ec)))/.95)
                    tt=t/mscale;rr=render/mscale;ee=ec/mscale;mm=mic/mscale
                    ac=aec(rr,mm);ao=aec(rr,ee)
                    lin,info=calibrated_linear(rr,mm)
                    eo,_=calibrated_linear(rr,ee)
                    stats[delay,ser,changed,'calibration'].append(info)
                    for name,z in [('mixed',mm),('aec3',ac),('linear_frozen',lin)]:
                        q=metrics(tt[16000:],z[16000:])
                        stats[delay,ser,changed,name].append(q)
                    for name,z in [('aec3_echo_only',ao),('linear_echo_only',eo)]:
                        stats[delay,ser,changed,name].append(10*np.log10(power(ee[16000:])/power(z[16000:])))
    for (delay,ser,changed,name),rows in sorted(stats.items()):
        if name=='calibration':v=dict(accepted=sum(x['calibration_accepted'] for x in rows),median_calibration_db=float(np.median([x['calibration_attenuation_db'] for x in rows])))
        elif name.endswith('_echo_only'):v=dict(echo_attenuation_db=float(np.median(rows)))
        else:
            v=dict(median_lag_samples=float(np.median([x['lag_samples'] for x in rows])),
                   p95_abs_lag_samples=float(np.percentile([abs(x['lag_samples']) for x in rows],95)),
                   zero_si_sdr_db=float(np.median([x['zero']['si_sdr_db'] for x in rows])),
                   aligned_si_sdr_db=float(np.median([x['aligned']['si_sdr_db'] for x in rows])),
                   aligned_projected_gain_db=float(np.median([x['aligned']['projected_gain_db'] for x in rows])))
        print(json.dumps(dict(experiment='team2_aec_linear_preserve_v2',delay_ms=delay,ser_db=ser,path_changed=changed,path=name,records=len(rows),speakers=len(groups),**v,release_eligible=False,scope='explicit simulated far-only calibration, frozen causal sparse linear path vs AEC3; same native cohort; stable and shifted path; offline target metrics, no physical validation'),allow_nan=False),flush=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(pathlib.Path(w))
