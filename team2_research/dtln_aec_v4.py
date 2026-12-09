"""DTLN-AEC 128 vs AEC3, public read speech and simulated echo.
Inference convention: Westhausen/Meyer ICASSP 2021, MIT DTLN-aec repository.
No raw recordings or model weights exported, no real-room or device claim.
"""
import argparse,pathlib,time,hashlib,json,urllib.request,collections
import numpy as np
from voice_real_pilot import out
from model_upgrade_queue import cohort
REV='9d24e128b4f409db18227b8babb343016625921f'
REPO='breizhn/DTLN-aec'
def asset(work,name):
    url=f'https://api.github.com/repos/{REPO}/contents/{name}?ref={REV}'
    with urllib.request.urlopen(url,timeout=30) as r:m=json.load(r)
    assert 0<m['size']<=20*1024**2 and m['type']=='file'
    with urllib.request.urlopen(f'https://raw.githubusercontent.com/{REPO}/{REV}/{name}',timeout=60) as r:b=r.read(20*1024**2+1)
    assert len(b)==m['size'] and hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==m['sha']
    p=work/pathlib.PurePosixPath(name).name;p.write_bytes(b);return p
def run(work):
    from tflite_runtime.interpreter import Interpreter
    from scipy.signal import lfilter
    from pywebrtc_audio import AudioProcessor
    assert 'Permission is hereby granted' in asset(work,'LICENSE').read_text()
    models=[asset(work,f'pretrained_models/dtln_aec_128_{i}.tflite') for i in (1,2)]
    out(dict(event='dtln_assets_verified',revision=REV,sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in models]))
    engines=[Interpreter(model_path=str(p),num_threads=1) for p in models]
    for m in engines:m.allocate_tensors()
    def dtln(mic,far):
        n=len(mic);a,b=engines;ai=a.get_input_details();ao=a.get_output_details();bi=b.get_input_details();bo=b.get_output_details()
        sa=np.zeros(ai[1]['shape'],dtype='float32');sb=np.zeros(bi[1]['shape'],dtype='float32')
        mic=np.pad(mic,(384,384+(-n)%128));far=np.pad(far,(384,384+(-n)%128))
        xm=np.zeros(512,dtype='float32');xf=xm.copy();buf=xm.copy();y=np.zeros(len(mic),dtype='float32')
        for j in range(0,len(mic)-384,128):
            xm=np.r_[xm[128:],mic[j:j+128]];xf=np.r_[xf[128:],far[j:j+128]]
            spec=np.fft.rfft(xm);fs=np.fft.rfft(xf)
            for ix,val in enumerate((np.abs(spec)[None,None,:],sa,np.abs(fs)[None,None,:])):a.set_tensor(ai[ix]['index'],val.astype('float32'))
            a.invoke();mask=a.get_tensor(ao[0]['index']);sa=a.get_tensor(ao[1]['index'])
            z=np.fft.irfft(spec*mask,n=512).reshape(1,1,512)
            for ix,val in enumerate((z,sb,xf[None,None,:])):b.set_tensor(bi[ix]['index'],val.astype('float32'))
            b.invoke();sb=b.get_tensor(bo[1]['index']);buf=np.r_[buf[128:],np.zeros(128,dtype='float32')]+b.get_tensor(bo[0]['index']).reshape(-1)
            y[j:j+128]=buf[:128]
        return y[384:384+n]
    def aec3(mic,far,delay):
        m=AudioProcessor(sample_rate=16000,echo_cancellation=True,noise_suppression=False,auto_gain_control=False,stream_delay_ms=delay)
        return np.concatenate([np.asarray(m.process(mic[j:j+160].copy(),far[j:j+160].copy()),dtype='float32') for j in range(0,len(mic),160)])
    rows=cohort(work)[:32];assert len(rows)>=24
    # Same mixtures for all algorithms; no threshold selection on evaluation cohort.
    results=collections.defaultdict(list)
    for i in range(0,len(rows)-1,2):
        near,far=rows[i][0],rows[i+1][0]
        n=min(len(near),len(far),80000)//640*640
        if n<32000:continue
        near=near[:n].astype('float32')*.5;far=far[:n].astype('float32')*.5
        for delay in (40,80):
            h=np.zeros(delay*16+641);h[delay*16]=.6;h[delay*16+160]=.2;h[-1]=.1
            echo=lfilter(h,[1],far).astype('float32')
            for double in (False,True):
                truth=near.copy() if double else np.zeros(n,dtype='float32');truth[:16000]=0
                raw=truth+echo;scale=max(1.,float(np.max(np.abs(raw)))/.95);truth/=scale;raw/=scale
                for name,fn in [('raw',lambda:raw),('aec3',lambda:aec3(raw,far/scale,delay)),('dtln128',lambda:dtln(raw,far/scale))]:
                    t=time.perf_counter();y=fn();elapsed=time.perf_counter()-t
                    assert y.shape==raw.shape and np.isfinite(y).all()
                    p=lambda v:float(np.mean(v[16000:]**2))+1e-12
                    improvement=10*np.log10(p(raw-truth)/p(y-truth))
                    results[(name,delay,double)].append((improvement,elapsed,n/16000))
    assert results
    for (name,delay,double),v in results.items():
        out(dict(experiment='dtln_aec_compare',model=name,delay_ms=delay,double_talk=double,scenarios=len(v),median_error_reduction_db=float(np.median([r[0] for r in v])),worse_fraction=float(np.mean([r[0]<-.1 for r in v])),rtf=sum(r[1] for r in v)/sum(r[2] for r in v),scope='simulated echo with public read speech; offline compensated DTLN output; physical latency not measured'))
    out(dict(status='COMPLETE_DEVELOPMENT_ONLY',release_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(a.work)
