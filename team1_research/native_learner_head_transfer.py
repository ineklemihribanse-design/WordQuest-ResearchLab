"""Actual native-to-learner transfer of the shared feature head.
Uses two pinned public LibriSpeech train shards and verified SpeechOcean TRAIN.
No frozen encoder pretraining claim: transfer is of A/B trainable feature heads.
No official test, no weights exported. All outputs aggregate.
"""
import argparse,collections,hashlib,io,json
from pathlib import Path
import numpy as np,torch,cmudict,parselmouth,pyarrow.parquet as pq,soundfile as sf
from torch import nn
from torch.nn import functional as F
from huggingface_hub import HfApi,hf_hub_download
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from learner_boundary_experts import PHONES,IDX,align
from physical_multiscale import all_features
from native100_incremental import model,labels,sha
from full_verified_parquet_bank import bank,TRAIN_SHA
from ctc_event_hard_negatives import metrics,select
NATIVE="openslr/librispeech_asr";REV="71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
LEARNER="mispeech/speechocean762";LREV="06385584fad212b26134c656fdd3ccf9f093f33e"
def native(work,cap):
    info=HfApi(token=False).dataset_info(NATIVE,revision=REV,files_metadata=True)
    candidates=[f for f in info.siblings if f.rfilename.startswith("clean/train.100/") and f.rfilename.endswith(".parquet")]
    assert len(candidates)>=2
    ex,m,tid,blank,stride,rec=model();lex=cmudict.dict()
    A=[];B=[];Y=[];H=[];speakers=collections.Counter();seen=set()
    for f in sorted(candidates,key=lambda x:x.rfilename)[:2]:
        path=Path(hf_hub_download(NATIVE,f.rfilename,repo_type="dataset",revision=REV,token=False,cache_dir=work/"native-cache"))
        assert f.lfs and f.lfs.sha256==sha(path)
        pf=pq.ParquetFile(path);used=0
        assert {"audio","text","speaker_id"}<=set(pf.schema_arrow.names)
        for batch in pf.iter_batches(batch_size=8,columns=["audio","text","speaker_id"]):
            for r in batch.to_pylist():
                sp=str(r["speaker_id"])
                if speakers[sp]>=80 or used>=cap:continue
                lab=labels(r["text"],lex)
                if lab is None:continue
                ref,mask=lab;blob=r["audio"]["bytes"];digest=hashlib.sha256(blob).hexdigest()
                if digest in seen:continue
                seen.add(digest)
                x,sr=sf.read(io.BytesIO(blob),dtype="float32")
                if sr!=16000 or x.ndim!=1 or not 8000<=len(x)<=240000 or not np.isfinite(x).all() or x.std()<1e-4:continue
                with torch.inference_mode():
                    o=m(**ex(x,sampling_rate=16000,return_tensors="pt"),output_hidden_states=True)
                lp=o.logits[0].log_softmax(-1).numpy();hid=o.hidden_states[-1][0].numpy()
                spans=align(lp,tid[ref],blank)
                if spans is None:continue
                centers=(np.arange(len(lp))*stride+(rec-1)/2)/16000
                snd=parselmouth.Sound(x,sampling_frequency=16000)
                p=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
                fm=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
                n=0
                for j,ss in enumerate(spans):
                    if not mask[j]:continue
                    q=lp[ss][:,tid];y=ref[j]
                    if (q.argmax(1)==y).mean()<.5 or np.exp(q[:,y]).max()<.5:continue
                    lo=max(0,centers[ss[0]]-stride/32000);hi=min(len(x)/16000,centers[ss[-1]]+stride/32000)
                    if hi-lo<.018:continue
                    ix=np.arange(max(0,ss[0]-1),min(len(lp),ss[-1]+2))
                    A.append(hid[ix].mean(0));B.append(all_features(x,lo,hi,p,fm));Y.append(y);H.append(digest);n+=1
                if n:used+=1;speakers[sp]+=1
            if used>=cap:break
        print("TRANSFER_NATIVE_SHARD",json.dumps(dict(usable_clips=used,cumulative_positions=len(Y),speakers=len(speakers))),flush=True)
    assert len(Y)>1000 and len(speakers)>=4
    print("TRANSFER_NATIVE_BANK",json.dumps(dict(positions=len(Y),clips=sum(speakers.values()),speakers=len(speakers),label_scope="teacher-consensus weak phone identity")),flush=True)
    return dict(A=np.stack(A).astype("f"),B=np.stack(B).astype("f"),Y=np.asarray(Y),H=np.asarray(H))
class Head(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(n,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,96),nn.GELU())
        self.obs=nn.Linear(96,39);self.exp=nn.Embedding(39,24)
        self.rank=nn.Linear(120,39);self.err=nn.Linear(120,1)
    def forward(self,x,e=None):
        z=self.shared(x);p=self.obs(z)
        if e is None:return p
        h=torch.cat([z,self.exp(e)],1)
        return p,self.rank(h),self.err(h).squeeze(1)
def fit(native,learner,kind,pre,parts):
    E,Y,S=learner["E"],learner["Y"],learner["S"];f,c,d=parts
    X=learner[kind][:,:768] if kind=="A" else learner[kind];N=native[kind]
    assert X.shape[1]==N.shape[1]
    # Same preprocessing and learner training schedule in every arm;
    # native input is never fitted on learner cal or dev.
    im=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True).fit(X[f]);X=im.transform(X);N=im.transform(N)
    sc=StandardScaler().fit(X[f]);X=sc.transform(X).clip(-10,10).astype("f");N=sc.transform(N).clip(-10,10).astype("f")
    torch.manual_seed(762);rng=np.random.default_rng(762);net=Head(X.shape[1])
    if pre:
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        for ep in range(4):
            losslist=[]
            for st in np.array_split(rng.permutation(len(N)),int(np.ceil(len(N)/512))):
                loss=F.cross_entropy(net(torch.from_numpy(N[st])),torch.from_numpy(native["Y"][st]).long())
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();losslist.append(float(loss.detach()))
            print("TRANSFER_PRETRAIN",json.dumps(dict(kind=kind,epoch=ep+1,loss=float(np.mean(losslist)))),flush=True)
    # Reset RNG and optimizer: identical learner sampling for both arms.
    rng=np.random.default_rng(999);opt=torch.optim.AdamW(net.parameters(),lr=.0007)
    for ep in range(12):
        losses=[]
        for st in np.array_split(rng.permutation(f),int(np.ceil(len(f)/256))):
            e=torch.from_numpy(E[st]).long();y=torch.from_numpy(Y[st]).long()
            obs,rank,det=net(torch.from_numpy(X[st]),e);err=(e!=y).float()
            w=torch.where(err>0,2.,1.+2*det.detach().sigmoid()**2)
            loss=F.cross_entropy(rank,y)+.4*F.cross_entropy(obs,y)+(w*F.binary_cross_entropy_with_logits(det,err,reduction="none")).mean()
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        print("TRANSFER_LEARNER_EPOCH",json.dumps(dict(kind=kind,pretrained=pre,epoch=ep+1,loss=float(np.mean(losses)))),flush=True)
    net.eval()
    with torch.inference_mode():
        idx=np.r_[c,d];e=torch.from_numpy(E[idx]).long();_,p,q=net(torch.from_numpy(X[idx]),e)
        p=p.softmax(1);p[torch.arange(len(e)),e]=0;p=p*q.sigmoid()[:,None];score,pred=p.max(1);score,pred=score.numpy(),pred.numpy()
    cs,ds=np.split(score,[len(c)]);cp,dp=np.split(pred,[len(c)])
    tc=E[c]!=Y[c];td=E[d]!=Y[d];ec=tc&(cp==Y[c]);ed=td&(dp==Y[d])
    gate,front=select(cs,ec,tc,S[c])
    print("TRANSFER_RESULT",json.dumps(dict(kind=kind,pretrained=pre,threshold=gate[0] if gate else None,development=metrics(ds,ed,td,S[d],gate[0] if gate else np.inf),frontier=metrics(ds,ed,td,S[d],front[0]) if front else None,binary_AP=float(average_precision_score(td,ds)),exact_AP=float(average_precision_score(ed,ds)),release_approved=False)),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--cap",type=int,default=640);a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    n=native(a.work,a.cap)
    path=Path(hf_hub_download(LEARNER,"data/train-00000-of-00001.parquet",repo_type="dataset",revision=LREV,token=False,cache_dir=a.work/"learner-cache"))
    assert sha(path)==TRAIN_SHA
    root=a.work/"learner-bank";root.mkdir();d=bank(path,root)
    assert not(set(n["H"])&set(d["H"]))
    S=d["S"];u=sorted(set(S),key=lambda s:hashlib.sha256(("partial-v1:"+s).encode()).digest());k=len(u)
    groups=[u[:int(.6*k)],u[int(.6*k):int(.8*k)],u[int(.8*k):]];parts=[np.flatnonzero(np.isin(S,g)) for g in groups]
    assert all((d["E"][i]!=d["Y"][i]).sum()>=20 for i in parts)
    print("TRANSFER_SPLIT",json.dumps(dict(learner_positions=list(map(len,parts)),learner_speakers=list(map(len,groups)),learner_errors=[int((d["E"][i]!=d["Y"][i]).sum()) for i in parts])),flush=True)
    for kind in ("A","B"):
        for pre in (False,True):fit(n,d,kind,pre,parts)
if __name__=="__main__":main()
