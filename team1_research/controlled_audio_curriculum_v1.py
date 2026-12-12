"""Controlled phone-conditioned waveform curriculum, research only.
Synthetic intent labels are not verified human pronunciations. Same real
fit/cal/dev speakers and feature extraction for all arms, no test tuning.
No audio, weights, or per-record data exported.
"""
import argparse,collections,hashlib,io,json,math,subprocess,unittest,wave
from pathlib import Path
import numpy as np
PAIRS=[("P","B"),("T","D"),("K","G"),("S","Z"),("TH","F"),("TH","S"),("DH","Z"),("F","V"),("SH","S"),("ZH","JH"),("CH","SH"),("L","R"),("M","N"),("N","NG"),("IY","IH"),("EH","AE"),("AH","AE"),("UW","UH")]
SYMBOL=dict(P="p",B="b",T="t",D="d",K="k",G="g",S="s",Z="z",TH="T",DH="D",F="f",V="v",SH="S",ZH="Z",CH="tS",JH="dZ",L="l",R="r",M="m",N="n",NG="N",IY="i:",IH="I",EH="E",AE="a",AH="V",UW="u:",UH="U")
VOWELS=set("IY IH EH AE AH UW UH".split())
def emit(tag,**d):print(tag,json.dumps(d,allow_nan=False),flush=True)
def render(seq,voice,speed):
    from scipy.signal import resample_poly
    cmd=["espeak","-v",voice,"-s",str(speed),"--stdout","[["+''.join(SYMBOL[p] for p in seq)+"]]"]
    raw=subprocess.check_output(cmd,timeout=15)
    if len(raw)>2_000_000:raise ValueError("oversize synthetic wave")
    with wave.open(io.BytesIO(raw)) as f:
        assert f.getnchannels()==1 and f.getsampwidth()==2
        sr=f.getframerate();x=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("f")/32768
    assert .1<len(x)/sr<5 and x.std()>.003 and np.isfinite(x).all()
    if sr!=16000:
        k=math.gcd(sr,16000);x=resample_poly(x,16000//k,sr//k).astype("f")
    return x

def designs():
    for a,b in PAIRS:
        ctx=[("B","T"),("D","K"),("M","S"),("K","N")] if a in VOWELS else [(p,p) for p in ("AE","IY","UW","EH")]
        for left,right in ctx:
            for voice in ("en-us+m1","en-us+f2"):
                for speed in (145,180):
                    yield (left,a,right),(left,b,right),voice,speed

def greedy(lp,blank):
    out=[];prev=-1
    for p in lp.argmax(1).tolist():
        if p!=blank and p!=prev:out.append(p)
        prev=p
    return out

def collect(work,cap):
    import torch
    from transformers import AutoFeatureExtractor,AutoModelForCTC
    from huggingface_hub import snapshot_download
    from expert_vote_training_v2 import data,posterior,MODEL,REV,PHONE,PID,norm
    torch.set_num_threads(2)
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=["config.json","model.safetensors","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"],token=False)
    enc=AutoModelForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    ex=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    vocab=json.loads((Path(folder)/"vocab.json").read_text());ids={norm(k):v for k,v in vocab.items() if norm(k) in PID};assert set(ids)==set(PHONE)
    tid=np.array([ids[p] for p in PHONE]);blank=enc.config.pad_token_id
    rng=np.random.default_rng(762)
    proj=(rng.normal(size=(enc.config.hidden_size,96))/np.sqrt(enc.config.hidden_size)).astype("f")
    def inference(x):
        with torch.inference_mode():
            o=enc(ex(x,sampling_rate=16000,return_tensors="pt").input_values,output_hidden_states=True)
            lp=o.logits[0].float().log_softmax(-1).numpy()
            z=o.hidden_states[8][0].float().numpy()@proj
        return lp,z
    def features(lp,z,ref):
        w=posterior(lp,tid[ref],blank)
        if w is None:return [None]*len(ref)
        dur=w.sum(1);wn=w/np.maximum(dur[:,None],1e-8);p=wn@np.exp(lp[:,tid]);mu=wn@z
        e=p[np.arange(len(ref)),ref];rivals=p.copy();rivals[np.arange(len(ref)),ref]=0
        f=np.c_[mu,p,np.eye(39,dtype="f")[ref],np.log(np.maximum(dur,.001)),np.log(np.maximum(e,1e-10)),np.log(np.maximum(rivals.max(1),1e-10))-np.log(np.maximum(e,1e-10))].astype("f")
        return [v if d>=.1 and np.isfinite(v).all() else None for v,d in zip(f,dur)]
    synth=[];audit=collections.Counter();seen=set()
    for a,b,voice,speed in designs():
        xa,xb=[render(seq,voice,speed) for seq in (a,b)]
        audit["waveforms_generated"]+=2
        if np.array_equal(xa,xb):audit["identical_pair"]+=1;continue
        for said,other,x in ((a,b,xa),(b,a,xb)):
            key=(said,other,voice,speed)
            if key in seen:continue
            seen.add(key);lp,z=inference(x)
            actual=np.array([PID[p] for p in said]);wrong=np.array([PID[p] for p in other])
            audit["greedy_intended_match"]+=greedy(lp,blank)==tid[actual].tolist()
            clean=features(lp,z,actual)[1];bad=features(lp,z,wrong)[1]
            if clean is None or bad is None:audit["uncovered_pair"]+=1;continue
            synth.extend([(clean,0.),(bad,1.)]);audit["accepted_pairs"]+=1
    assert len(synth)>=100 and len(synth)%2==0
    emit("CURRICULUM_SYNTH",counts=dict(audit),features=len(synth),human_verified=False,scope="paired synthesizer intent; greedy match is diagnostic only")
    records=data(work);groups=collections.defaultdict(list)
    for r,x in records:groups[r[1]].append((r,x))
    selected=[]
    for sp in sorted(groups):
        group=groups[sp];selected.extend(group[i] for i in rng.permutation(len(group))[:cap])
    del groups,records
    rows=collections.defaultdict(list)
    for i,((part,sp,ref,y,avg),x) in enumerate(selected):
        f=features(*inference(x),ref) if x is not None else [None]*len(ref)
        for j in np.flatnonzero(np.isfinite(y).all(1)):rows[part].append((sp,int(ref[j]),y[j],f[j]))
        if (i+1)%100==0:emit("CURRICULUM_PROGRESS",records=i+1,total=len(selected))
    emit("CURRICULUM_REAL",records=len(selected),slots={k:len(v) for k,v in rows.items()},coverage={k:sum(r[3] is not None for r in v) for k,v in rows.items()})
    return synth,rows

def train(synth,rows,epochs=20):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from expert_vote_training_v2 import choose
    from expert_vote_acceptance_audit_v1 import evaluate
    torch.set_num_threads(2)
    groups={k:{r[0] for r in rows[k]} for k in ("fit","cal","dev")}
    assert not(groups["fit"]&groups["cal"] or groups["fit"]&groups["dev"] or groups["cal"]&groups["dev"])
    def arrays(k):
        rs=rows[k];ix=np.array([i for i,r in enumerate(rs) if r[3] is not None],dtype=int)
        return ix,np.stack([rs[i][3] for i in ix]),np.stack([r[2] for r in rs])
    parts={k:arrays(k) for k in ("fit","cal","dev")}
    fi,fx,fy=parts["fit"];mu=fx.mean(0);sd=np.maximum(fx.std(0),1e-5)
    def tensor(x):return torch.from_numpy(np.clip((x-mu)/sd,-12,12).astype("f"))
    real=tensor(fx);rv=torch.from_numpy((np.rint(fy[fi,0]*5)/5).astype("f"))
    sx=tensor(np.stack([r[0] for r in synth]));sy=torch.tensor([r[1] for r in synth],dtype=torch.float32)
    for arm in ("real_only","synthetic_pretrain_then_real","shuffled_synthetic_control"):
        torch.manual_seed(762)
        model=nn.Sequential(nn.Linear(real.shape[1],128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        def stage(x,y,steps,seed):
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02);g=torch.Generator().manual_seed(seed)
            for ep in range(steps):
                for ix in torch.randperm(len(x),generator=g).split(256):
                    q=model(x[ix]).flatten();v=y[ix]
                    loss=(F.binary_cross_entropy_with_logits(q,v,reduction="none")*(1+3*v)).mean()
                    opt.zero_grad();loss.backward();opt.step()
            emit("CURRICULUM_STAGE",arm=arm,epochs=steps,loss=float(loss.detach()))
        if arm!="real_only":
            labels=sy if arm=="synthetic_pretrain_then_real" else sy[torch.randperm(len(sy),generator=torch.Generator().manual_seed(761))]
            stage(sx,labels,12,763)
        stage(real,rv,epochs,764)
        model.eval();pred={}
        for k in ("cal","dev"):
            ix,x,y=parts[k];q=np.full(len(y),-np.inf)
            with torch.inference_mode():q[ix]=torch.cat([model(b).flatten().sigmoid() for b in tensor(x).split(512)]).numpy()
            pred[k]=q
        strict,front=choose(parts["cal"][2],pred["cal"])
        for policy,t in (("strict",strict),("frontier",front)):
            for k in ("cal","dev"):
                rs=rows[k];r=evaluate(parts[k][2],pred[k],np.array([v[0] for v in rs]),np.array([v[1] for v in rs],dtype=int),t,bootstrap=200)
                emit("CURRICULUM_RESULT",arm=arm,policy=policy,split=k,threshold=t,metrics=r["total"],intervals=r["cluster_intervals"],release_eligible=False)
    emit("CURRICULUM_TERMINAL",scope="synthetic substitutions only; real majority error evaluation; reused official cohort; frozen encoder; not exact natural edit diagnosis",release_eligible=False)

class Tests(unittest.TestCase):
    def test_design(self):
        ds=list(designs());self.assertEqual(len(ds),288)
        for a,b,v,s in ds:self.assertEqual(a[::2],b[::2]);self.assertNotEqual(a[1],b[1])
    def test_wave(self):
        a=render(("AE","P","AE"),"en-us+m1",145);b=render(("AE","B","AE"),"en-us+m1",145)
        self.assertFalse(np.array_equal(a,b))
    def test_greedy(self):self.assertEqual(greedy(np.eye(3)[[1,1,0,1,2,2]],0),[1,1,2])
    def test_training(self):
        rng=np.random.default_rng(762)
        synth=[(rng.normal(size=6).astype("f"),float(i%2)) for i in range(100)]
        rows={}
        for k,n in (("fit",100),("cal",31),("dev",47)):
            rows[k]=[(k+str(i%5),i%39,np.array([1,0,0] if i%5==0 else [0,0,1],dtype="f"),None if i%17==0 else rng.normal(size=6).astype("f")) for i in range(n)]
        import contextlib
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):train(synth,rows,2)
        lines=[json.loads(s.split(" ",1)[1]) for s in buf.getvalue().splitlines() if s.startswith("CURRICULUM_RESULT ")]
        self.assertEqual(len(lines),12)
        for r in lines:self.assertEqual(r["metrics"]["slots"],len(rows[r["split"]]))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path);p.add_argument("--per-speaker",type=int,default=4);a=p.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.work:a.work.mkdir(parents=True,exist_ok=True);train(*collect(a.work,a.per_speaker))
