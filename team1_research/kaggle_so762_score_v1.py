"""SpeechOcean762: independent 2500 official-train utterances, speaker-disjoint internal validation.
Official test never opened for evaluation/selection; aggregate scores only.
CC BY 4.0 OpenSLR SLR101; Zhang et al., Interspeech 2021.
Frozen acoustic representation + multi-output pronunciation-score regressors.
No substitution ground truth inferred from numeric scores.
"""
import argparse,collections,hashlib,json,multiprocessing as mp,tarfile,tempfile,urllib.request,io,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.stats import pearsonr,spearmanr
from huggingface_hub import snapshot_download
from transformers import AutoModel
URL="https://www.openslr.org/resources/101/speechocean762.tar.gz"
PINS={"hubert":("Peacockery/hubert-base-phoneme-en","132c3327b3150dc081f14035e1d31adb6db5074a"),"wavlm":("microsoft/wavlm-base-plus","4c66d4806a428f2e922ccfa1a962776e232d487b")}
TARGETS=("accuracy","fluency","prosodic","completeness","total")

def collect(root):
    archive=root/"so.tar.gz"
    with urllib.request.urlopen(URL,timeout=120) as src,archive.open("wb") as dst:
        while True:
            b=src.read(1024*1024)
            if not b:break
            dst.write(b)
            if dst.tell()>800*1024**2:raise ValueError("archive exceeds budget")
    sha=hashlib.file_digest(archive.open("rb"),"sha256").hexdigest()
    rows=[];audit=collections.Counter()
    with tarfile.open(archive,"r:gz") as tar:
        members={m.name:m for m in tar.getmembers() if m.isfile()}
        def get(suffix):
            matches=[m for k,m in members.items() if k.endswith(suffix)]
            assert len(matches)==1,suffix
            with tar.extractfile(matches[0]) as f:return f.read()
        scores=json.loads(get("/scores.json"))
        train=dict(line.split(maxsplit=1) for line in get("/train/utt2spk").decode().splitlines() if line.strip())
        test=dict(line.split(maxsplit=1) for line in get("/test/utt2spk").decode().splitlines() if line.strip())
        assert len(train)==len(test)==2500 and not set(train)&set(test)
        assert not set(train.values())&set(test.values())
        speakers=sorted(set(train.values()),key=lambda s:hashlib.sha256(("so762-v1:"+s).encode()).digest())
        cal=set(speakers[:max(1,len(speakers)//5)])
        wavs={Path(k).stem:m for k,m in members.items() if k.lower().endswith(".wav") and Path(k).stem in train}
        assert len(wavs)==2500
        seen={}
        for u,sp in sorted(train.items()):
            r=scores[u]
            y=np.array([r[k] for k in TARGETS],dtype="f")
            if not np.isfinite(y).all() or np.any(y<0) or np.any(y>10):audit["bad_scores"]+=1;continue
            with tar.extractfile(wavs[u]) as f:b=f.read()
            digest=hashlib.sha256(b).hexdigest()
            if digest in seen:
                if seen[digest]!=sp:raise ValueError("cross speaker duplicate")
                audit["duplicate"]+=1;continue
            seen[digest]=sp
            sr,x=wavfile.read(io.BytesIO(b))
            if x.ndim!=1 or x.dtype!=np.int16:audit["invalid_audio"]+=1;continue
            x=x.astype("f")/32768
            if sr!=16000:
                g=np.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
            if not .25<=len(x)/16000<=15 or not np.isfinite(x).all() or x.std()<1e-5:audit["invalid_audio"]+=1;continue
            x=(x-x.mean())/max(x.std(),1e-5)
            rows.append((sp,"cal" if sp in cal else "fit",x,y/10))
    assert len(rows)>=2000
    print("SO762_DATA",json.dumps({"archive_sha256":sha,"train_manifest":2500,"official_test_held_out":2500,"used":len(rows),"fit_speakers":len({r[0] for r in rows if r[1]=="fit"}),"cal_speakers":len({r[0] for r in rows if r[1]=="cal"}),"audit":dict(audit)}),flush=True)
    return rows

def worker(gpu,kind,folder,rows,out):
    torch.set_num_threads(2);torch.manual_seed(762);torch.cuda.set_device(gpu);device=f"cuda:{gpu}"
    net=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=Path(folder,"model.safetensors").exists(),weights_only=True).to(device).eval()
    features=[]
    with torch.inference_mode():
        for st in range(0,len(rows),8):
            rr=rows[st:st+8];lengths=torch.tensor([len(r[2]) for r in rr],device=device)
            x=torch.zeros((len(rr),int(lengths.max())),device=device)
            for j,r in enumerate(rr):x[j,:len(r[2])]=torch.from_numpy(r[2]).to(device)
            mask=torch.arange(x.shape[1],device=device)[None,:]<lengths[:,None]
            with torch.autocast("cuda",dtype=torch.float16):
                z=net(x,attention_mask=mask.long(),output_hidden_states=True).hidden_states
            lens=net._get_feat_extract_output_lengths(lengths)
            feats=[]
            for h in (z[len(z)//2],z[-1]):
                h=h.float();m=(torch.arange(h.shape[1],device=device)[None,:]<lens[:,None])[:,:,None]
                mu=(h*m).sum(1)/lens[:,None];var=((h-mu[:,None])**2*m).sum(1)/lens[:,None]
                feats.extend([mu,var.clamp_min(1e-8).sqrt()])
            features.append(torch.cat(feats,dim=1).cpu())
            if st%400==0:print("SO762_FEATURES",kind,st,len(rows),flush=True)
    del net;torch.cuda.empty_cache()
    X=torch.cat(features).to(device);Y=torch.tensor(np.stack([r[3] for r in rows]),device=device)
    fit=torch.tensor([r[1]=="fit" for r in rows],device=device);cal=~fit
    mu=X[fit].mean(0);sd=X[fit].std(0).clamp_min(1e-4);X=(X-mu)/sd
    # No validation-driven early stopping; fixed 20 epochs, compare two heads.
    report=[]
    for hidden in (0,128):
        torch.manual_seed(762)
        model=(nn.Linear(X.shape[1],len(TARGETS)) if not hidden else nn.Sequential(nn.Linear(X.shape[1],hidden),nn.GELU(),nn.Dropout(.2),nn.Linear(hidden,len(TARGETS)))).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
        ids=fit.nonzero().flatten()
        for ep in range(20):
            model.train()
            for ix in ids[torch.randperm(len(ids),device=device)].split(64):
                loss=nn.functional.mse_loss(model(X[ix]),Y[ix])
                opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():p=model(X[cal]).clamp(0,1).cpu().numpy()*10
        y=Y[cal].cpu().numpy()*10
        metrics={}
        for j,k in enumerate(TARGETS):
            def finite(v):return float(v) if np.isfinite(v) else None
            metrics[k]={"mae":float(np.abs(p[:,j]-y[:,j]).mean()),"pearson":finite(pearsonr(p[:,j],y[:,j]).statistic),"spearman":finite(spearmanr(p[:,j],y[:,j]).statistic)}
        report.append({"head":"linear" if not hidden else "mlp128","metrics":metrics})
    path=Path(out)/f"so762_{kind}.json";path.write_text(json.dumps({"encoder":kind,"status":"completed","fit":int(fit.sum()),"cal":int(cal.sum()),"heads":report,"official_test_untouched":True,"release_approved":False},allow_nan=False))

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.device_count()==2
    with tempfile.TemporaryDirectory(prefix="so762-research-") as tmp:
        rows=collect(Path(tmp))
        folders={k:snapshot_download(repo,revision=rev,allow_patterns=["config.json","model.safetensors","pytorch_model.bin","preprocessor_config.json"]) for k,(repo,rev) in PINS.items()}
        ctx=mp.get_context("spawn");jobs=[ctx.Process(target=worker,args=(i,k,folders[k],rows,str(a.out))) for i,k in enumerate(PINS)]
        for j in jobs:j.start()
        for j in jobs:j.join()
        reports=[]
        for k,j in zip(PINS,jobs):
            f=a.out/f"so762_{k}.json"
            reports.append(json.loads(f.read_text()) if j.exitcode==0 and f.exists() else {"encoder":k,"status":"failed","exit":j.exitcode})
        (a.out/"so762_summary.json").write_text(json.dumps({"reports":reports,"official_test_untouched":True,"release_approved":False},allow_nan=False))
        assert any(r["status"]=="completed" for r in reports)
if __name__=="__main__":main()
