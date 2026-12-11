"""Actual shared PCM pipeline on one pinned upstream Moonshine sample.
Research only; no microphone, independent accuracy, playback or user audio.
No teacher approval registry; never emit a diagnosis or synthesize on abstain."""
import argparse,json,subprocess,sys,time,resource
from pathlib import Path
import numpy as np
from real_mobile_pack_v1 import ROOT,session,verify
from real_multifile_pack_v1 import verify as verify_multi,moon_sample
def timed(fn):
    t=time.perf_counter();v=fn();return v,(time.perf_counter()-t)*1000
def run(contract):
    sys.path.insert(0,str(contract))
    from joint_pcm_contract_v1 import Turn,ContractError
    from joint_turn_guard_v1 import TurnGuard
    for n in ("prepare_model.py","prepare_vad.py","prepare_quality.py","prepare_moonshine.py"):
        subprocess.run([sys.executable,"-u",str(ROOT/"android-lab"/n)],cwd=ROOT,check=True)
    assets=ROOT/"android-lab/app/src/main/assets"
    base=verify(assets/"baseline","baseline");vad=verify(assets/"silero","silero")
    q,_=verify_multi(assets/"dnsmos","dnsmos");m,_=verify_multi(assets/"moonshine","moonshine")
    x=moon_sample(m);assert 320<=len(x)<=480000
    p=np.rint(np.clip(x,-1,32767/32768)*32768).astype("<i2")
    p=np.pad(p,(0,(-len(p))%320)).astype("<i2")
    assert len(p)<=480000
    import sherpa_onnx as so
    v=session(assets/"silero/model.onnx");d=session(assets/"dnsmos/model.onnx");b=session(assets/"baseline/model.onnx")
    r=so.OfflineRecognizer.from_moonshine(preprocessor=str(assets/"moonshine/preprocess.onnx"),encoder=str(assets/"moonshine/encode.int8.onnx"),uncached_decoder=str(assets/"moonshine/uncached_decode.int8.onnx"),cached_decoder=str(assets/"moonshine/cached_decode.int8.onnx"),tokens=str(assets/"moonshine/tokens.txt"),num_threads=2,provider="cpu")
    def vad_run(x):
        state=np.zeros((2,1,128),np.float32);ctx=np.zeros((1,64),np.float32);scores=[]
        z=np.pad(x,(0,(-len(x))%512))
        for i in range(0,len(z),512):
            xx=np.concatenate([ctx,z[i:i+512].reshape(1,512)],axis=1)
            y,state=v.run(["output","stateN"],dict(input=xx,state=state,sr=np.array(16000,dtype=np.int64)))
            assert y.shape==(1,1) and np.isfinite(state).all() and 0<=y.item()<=1
            scores.append(float(y.item()));ctx=xx[:,-64:].copy()
        return scores
    def asr_run(x):
        s=r.create_stream();s.accept_waveform(16000,x);r.decode_stream(s);return s.result.text
    def phone_run(x):
        xx=(x-x.mean())/max(float(x.std()),1e-7)
        y=b.run([base["output"]],{base["input"]:xx.reshape(1,-1)})[0]
        if base["layout"]=="BCT":y=y.transpose(0,2,1)
        assert y.ndim==3 and y.shape[0]==1 and y.shape[2]==base["channels"] and np.isfinite(y).all()
        return y.shape[1]
    def quality_run(x):
        y=d.run(None,{q["input"]:np.resize(x,144160).reshape(1,-1).astype("f")})[0]
        assert y.size==3 and np.isfinite(y).all()
        return y.reshape(-1).tolist()
    for name,pcm in (("original",p),("silence",np.zeros_like(p)),("clipped",np.full_like(p,32767))):
        t=Turn()
        for i in range(0,len(pcm),320):t.append(i//320,i,pcm[i:i+320].tobytes())
        signal=pcm.astype("f")/32768
        scores,vt=timed(lambda:vad_run(signal));quality,qt=timed(lambda:quality_run(signal))
        rms=float(np.sqrt(np.mean(signal**2)));clip=float(np.mean(np.abs(pcm.astype(np.int32))>=32760))
        speech=bool(max(scores)>=.5)
        valid=speech and rms>=100/32768 and clip<.01
        transcript="";at=pt=None;frames=None
        if valid:
            transcript,at=timed(lambda:asr_run(signal));frames,pt=timed(lambda:phone_run(signal))
        assert isinstance(transcript,str)
        # Nonempty ASR is only a transport smoke, not calibrated confidence.
        ok=bool(transcript.strip())
        outcome=t.finish(vad_speech=speech,asr_ok=ok,teacher_gate=False)
        g=TurnGuard();token=g.start();g.accept(token,"audio_ready",valid)
        if valid:
            g.accept(token,"transcript_ready",ok)
            if ok:g.accept(token,"review_ready",False)
        assert not g.may_play(token) and not g.accept(token,"reply_approved",True)
        if name!="original":assert outcome=="retry_audio" and not valid
        else:assert valid and ok and outcome=="abstain_feedback"
        # Cancellation during actual-input replay: late callback is rejected.
        cancel=g.start();g.accept(cancel,"audio_ready",True);assert g.cancel(cancel)
        assert not g.accept(cancel,"transcript_ready",True) and not g.may_play(cancel)
        print("JOINT_REAL_PCM",json.dumps(dict(case=name,samples=len(pcm),frames20ms=len(pcm)//320,rms=rms,clip_fraction=clip,vad_max=max(scores),vad_positive=speech,dnsmos_raw=quality,asr_nonempty=ok,asr_words=len(transcript.split()),phone_frames=frames,decision=outcome,teacher_feedback=False,tts_started=False,late_callback_rejected=True,latency_ms=dict(vad=vt,quality=qt,asr=at,phone=pt),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_eligible=False,scope="single pinned public sample and two controls; provisional thresholds; Linux CPU, no actual microphone/playback or diagnosis"),allow_nan=False),flush=True)
    print("JOINT_REAL_PCM_TERMINAL",json.dumps(dict(cases=3,actual_models=4,release_eligible=False,physical_device=False,teacher_approved=False),allow_nan=False),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--contract",type=Path,required=True);run(a.parse_args().contract)
