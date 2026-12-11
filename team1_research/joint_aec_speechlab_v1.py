"""Cross-team research trial: actual Team2 native AEC3 + real learner
waveforms + Team1 prompt-free HuBERT + shared quality/teacher bridge.
Simulated playback path, no physical clock/AEC alignment or policy approval.
L2-ARCTIC CC BY-NC; aggregate only; no audio/weights exported."""
import argparse,collections,hashlib,json,math,os,subprocess,time
from pathlib import Path
import numpy as np
import torch
import webrtcvad
from scipy.io import wavfile
from scipy.signal import resample_poly,lfilter
from learner_boundary_experts import acquire,parse,SPLIT,PHONES
from ctc_event_hard_negatives import get_model,canonical
from prompt_free_sequence_v1 import decode,align
from team1_research.quality_ingress_v1 import QualityContext,inspect_quality
from team1_research.pronunciation_producer_v1 import produce
from team2_research.pronunciation_bridge_v1 import PronunciationBridge
def emit(tag,**v):print(tag,json.dumps(v,allow_nan=False),flush=True)
def pcm(x):return np.clip(x*32768,-32768,32767).astype("<i2").tobytes()
def load(path):
    sr,x=wavfile.read(path)
    if x.ndim!=1 or x.dtype!=np.int16 or sr<=0:return None
    x=x.astype("f")/32768
    if sr!=16000:
        d=math.gcd(sr,16000);x=resample_poly(x,16000//d,sr//d).astype("f")
    if not 1<=len(x)/16000<=10 or not np.isfinite(x).all():return None
    return np.pad(x,(0,(-len(x))%160)).clip(-1,1)
def aec(far,mic):
    assert far.shape==mic.shape and len(mic)%160==0 and len(mic)<=160000
    proc=subprocess.run([os.environ["AEC3_BIN"]],input=np.r_[far,mic].astype("<f4").tobytes(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=30)
    y=np.frombuffer(proc.stdout,dtype="<f4").copy()
    assert y.shape==mic.shape and np.isfinite(y).all()
    return np.clip(y,-1,1)
def evidence(bridge,uid,near,far,active):
    # Same sample stream sent to acoustic inference and the existing bridge.
    # Capture and render counters separate; simulated clock only.
    vad=webrtcvad.Vad(2);speech=0
    for j in range(0,len(near),160):
        b=pcm(near[j:j+160])
        assert bridge.frame(uid,"capture",j//160,j,160,b,route="simulated",resample_version="r1")
        speech+=int(vad.is_speech(b,16000))
        if active:assert bridge.frame(uid,"render",j//160,j,160,pcm(far[j:j+160]),route="simulated",resample_version="r1")
    ctx=QualityContext(bridge.session_id,uid,"simulated","r1","sim-clock",len(near),active)
    # No real SNR or physical alignment measurement, no self-asserted approval.
    ev=dict(session_id=ctx.session_id,utterance_id=uid,route=ctx.route,resample_version=ctx.resample_version,clock_id=ctx.clock_id,sample_rate=16000,channels=1,encoding="pcm16le",start_sample=0,end_sample=len(near),render_active=active,discontinuity=False,dropped_samples=0,clip_fraction=float(np.mean(abs(near)>=.995)),snr_db=None,vad_status="speech_present" if speech else "unknown",echo_status="unknown",double_talk="unknown",aec_status="unknown",alignment_error_samples=None,render_clock_id=ctx.clock_id if active else None)
    q=inspect_quality(ctx,ev)
    assert q["quality"]!="good"
    assert bridge.finalize(uid,quality=q["quality"])
    return q,speech/(len(near)//160)
def measure(ref,gg,auto,obs,ct):
    ss,gs=align([v[1] for v in auto],obs)
    for i,r in enumerate(ref):
        if r[3] not in ("none","substitution","deletion"):continue
        cand=ss[i];ep=r[1]
        for k,proposed,correct in (("sub",cand is not None and cand[0]>=0 and cand[0]!=ep,cand is not None and cand[0]==r[2]),("del",cand is None,cand is None)):
            event=r[3]==("substitution" if k=="sub" else "deletion")
            ct[k+"_events"]+=int(event);ct[k+"_alerts"]+=int(proposed);ct[k+"_true"]+=int(event and proposed and correct);ct[k+"_clean"]+=int(r[3]=="none");ct[k+"_false_clean"]+=int(r[3]=="none" and proposed)
    for i in range(1,len(ref)):
        g=gg[i]
        if len(g)>1 or (g and g[0]<0) or any(ref[j][3]=="unknown" for j in (i-1,i)):continue
        p=gs[i];proposed=len(p)==1 and p[0][0]>=0;event=bool(g)
        ct["ins_events"]+=int(event);ct["ins_alerts"]+=int(proposed);ct["ins_true"]+=int(event and proposed and p[0][0]==g[0]);ct["ins_clean"]+=int(not event);ct["ins_false_clean"]+=int(not event and proposed)
    return ss,gs
def run(work,cap):
    ex,m,tid,blank,st,rf=get_model();pool=collections.defaultdict(list);seen={};audit=collections.Counter()
    for g,a,w,sp in acquire(work,cap):
        auto=parse(a.read_text(encoding="utf-8-sig"));gold=parse(g.read_text(encoding="utf-8-sig"));z=canonical(gold,auto)
        if z is None or not auto or any(v[1]<0 for v in auto):audit["unmatched"]+=1;continue
        h=hashlib.sha256(w.read_bytes()).hexdigest()
        if h in seen:
            if seen[h]!=sp:raise ValueError("duplicate across speakers")
            continue
        seen[h]=sp;x=load(w)
        if x is None or auto[-1][5]>len(x)/16000+.02:audit["audio_excluded"]+=1;continue
        pool[SPLIT[sp]].append((sp,x,auto,*z))
    assert all(len({r[0] for r in pool[s]})>=3 for s in ("fit","cal","dev"))
    rng=np.random.default_rng(762);counts=collections.defaultdict(collections.Counter);runtime=collections.defaultdict(list)
    for split,rs in pool.items():
        for i,(sp,x,auto,ref,gg) in enumerate(rs):
            far=next(rs[j%len(rs)][1] for j in range(i+1,i+len(rs)) if rs[j%len(rs)][0]!=sp)
            far=np.resize(far,len(x)).astype("f")
            delay=int(rng.choice([480,1120,1760]));h=np.zeros(delay+481);h[delay]=.65;h[delay+160]=.2;h[-1]=.12
            echo=lfilter(h,[1],far).astype("f")
            target=x*.6;scale=np.sqrt((np.mean(target*target)+1e-8)/(np.mean(echo*echo)+1e-8))
            echo*=scale;render=far*scale
            peak=max(1.,float(np.max(abs(target+echo)))/.95,float(np.max(abs(render)))/.95)
            target=target/peak;render=render/peak;mic=(target+echo/peak).clip(-1,1).astype("f")
            begin=time.perf_counter();cleaned=aec(render.astype("f"),mic);runtime[split].append((time.perf_counter()-begin)*1000)
            for mode,v,active in (("original",target,False),("mixed",mic,True),("aec3",cleaned,True)):
                c=counts[(split,mode)];b=PronunciationBridge();uid=b.begin("exercise","simulated","r1")
                q,vad=evidence(b,uid,v,render,active)
                # Inference on exactly the quantized PCM that was ingested.
                samples=np.frombuffer(pcm(v),dtype="<i2").astype("f")/32768
                with torch.inference_mode():p=m(**ex(samples,sampling_rate=16000,return_tensors="pt")).logits[0].softmax(-1).numpy()
                obs=decode(p,tid,blank);slots,gaps=measure(ref,gg,auto,obs,c)
                c["utterances"]+=1;c["decoded_phones"]+=len(obs);c["vad_frames_sum"]+=vad
                c["quality_unknown_or_poor"]+=int(q["quality"]!="good")
                # Pass one actual decoded hypothesis (or neutral no-event) to
                # the producer. Never inject gold labels into the producer.
                hypothesis=None
                for j,item in enumerate(slots):
                    e=auto[j][1];lo,hi=auto[j][4:6]
                    if item is None:hypothesis=("del",PHONES[e],None,lo,lo);break
                    if 0<=item[0]<39 and item[0]!=e:
                        hypothesis=("sub",PHONES[e],PHONES[item[0]],lo,hi);break
                if hypothesis is None:
                    for j in range(1,len(auto)):
                        if len(gaps[j])==1 and gaps[j][0][0]>=0:
                            lo=auto[j-1][5];hi=min(len(v)/16000,lo+.04)
                            if hi>lo:hypothesis=("ins",None,PHONES[gaps[j][0][0]],lo,hi);break
                kind,ep,ob,lo,hi=hypothesis or ("none",None,None,0.,len(v)/16000)
                event=produce(session_id=b.session_id,utterance_id=uid,reference_id="exercise",event_id="event1",start_sample=max(0,int(lo*16000)),end_sample=min(len(v),int(hi*16000)),capture_samples=len(v),quality=q["quality"],kind=kind,expected=ep,observed=ob)
                feedback=b.feedback(event)
                assert event["expected_phone"] is None and event["observed_phone"] is None and event["confidence"] is None
                assert feedback["action"]=="abstain" and feedback["reply"] is not None
                c["safe_abstentions"]+=1
                assert b.feedback(event)["action"]=="discard";c["duplicate_discard"]+=1
                b.begin("next","simulated","r1");assert b.feedback(event)["action"]=="discard";c["stale_discard"]+=1
    for (split,mode),c in counts.items():
        metrics={}
        for k in ("sub","del","ins"):
            tp=c[k+"_true"];n=c[k+"_alerts"];events=c[k+"_events"];clean=c[k+"_clean"]
            metrics[k]=dict(events=events,alerts=n,true=tp,precision=tp/n if n else None,recall=tp/max(1,events),clean_far=c[k+"_false_clean"]/max(1,clean))
        emit("JOINT_AUDIO_RESULT",split=split,condition=mode,utterances=c["utterances"],quality_unknown_or_poor=c["quality_unknown_or_poor"],safe_abstentions=c["safe_abstentions"],duplicate_discard=c["duplicate_discard"],stale_discard=c["stale_discard"],vad_fraction=c["vad_frames_sum"]/c["utterances"],raw_unthresholded_edits=metrics,release_approved=False)
    emit("JOINT_AUDIO_TERMINAL",audit=dict(audit),speakers={s:len({r[0] for r in rs}) for s,rs in pool.items()},aec_subprocess_p95_ms={s:float(np.percentile(v,95)) for s,v in runtime.items()},scope="real learner audio, simulated separate playback echo, actual native Team2 AEC3 and Team1 HuBERT and shared adapter, no physical device or approved diagnosis; subprocess duration not audible latency",release_approved=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);ap.add_argument("--cap",type=int,default=6);a=ap.parse_args();a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.work,a.cap)
