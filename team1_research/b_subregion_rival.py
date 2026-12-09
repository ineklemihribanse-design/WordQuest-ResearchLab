"""Independent B acoustic specialist: temporal subregions, formant trajectories,
shared phonological tasks and target-conditioned rival heads.
L2-ARCTIC NC research only. Full matched cohort, mixed fit windows,
automatic held windows. No physical articulator ground truth or OTTC claim.
No records, features or model weights exported.
"""
import argparse,collections,json,hashlib
from pathlib import Path
import numpy as np
import parselmouth,torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from learner_boundary_experts import PHONES,IDX,SPLIT,parse,acoustic
from physical_multiscale import ATTR,all_features
from full_l2_target_experts import tree,sha_file
from ctc_event_hard_negatives import select,metrics
PAIRS=[("IH","IY"),("AE","EH"),("TH","T"),("DH","D"),("D","T"),("B","P"),("G","K"),("R","L"),("W","V"),("S","SH"),("UH","UW")]
def three(x,lo,hi,p,f):
    base=all_features(x,lo,hi,p,f)
    # Three ordered regions, not claimed to be real articulatory stages.
    # Retain the complete feature baseline and append trajectory/transition cues.
    d=hi-lo;parts=[]
    for a,b in ((0,1/3),(1/3,2/3),(2/3,1)):
        l=lo+d*a;h=lo+d*b
        z=acoustic(x,l,h)
        t=(l+h)/2;hz=p.get_value_at_time(t)
        v=[f.get_value_at_time(j,t) for j in (1,2,3)]
        if not(np.isfinite(hz) and 60<=hz<=450 and all(np.isfinite(v)) and 150<=v[0]<v[1]<v[2]<=5000):v=[np.nan]*3
        else:v=[np.log(v[0]),np.log(v[1]/v[0]),np.log(v[2]/v[1])]
        parts.append(np.r_[z,v])
    q=np.stack(parts)
    return np.r_[base,q.reshape(-1),q[1]-q[0],q[2]-q[1]].astype("f")
def collect(work):
    pieces=[];seen={};audit=collections.Counter()
    for sp,clips in tree(work):
        rows=[]
        for g,a,w in clips:
            audit["attempted"]+=1
            gold=[r for r in parse(g.read_text(encoding="utf-8-sig")) if r[3]!="insertion"];auto=parse(a.read_text(encoding="utf-8-sig"))
            if [r[0] for r in gold]!=[r[0] for r in auto] or not auto:audit["sequence_mismatch"]+=1;continue
            digest=sha_file(w)
            if digest in seen:
                if seen[digest]!=sp:raise ValueError("cross-speaker duplicate")
                continue
            seen[digest]=sp
            sr,x=wavfile.read(w)
            if x.ndim!=1 or x.dtype!=np.int16:continue
            x=x.astype("f")/32768.
            if sr!=16000:x=resample_poly(x,16000,sr)
            dur=len(x)/16000
            if not .5<=dur<=15 or not np.isfinite(x).all():continue
            snd=parselmouth.Sound(x,sampling_frequency=16000)
            p=snd.to_pitch(time_step=.01,pitch_floor=60,pitch_ceiling=450)
            f=snd.to_formant_burg(time_step=.01,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
            used=0
            for j,(r,t) in enumerate(zip(gold,auto)):
                _,e,y,k,lo,hi=r;al,ah=t[4:]
                if min(e,y)<0 or k not in ("none","substitution"):continue
                if not(0<=lo<hi<=dur+.0001 and 0<=al<ah<=dur+.0001 and min(hi-lo,ah-al)>=.02):continue
                l,h=(lo,min(hi,dur)) if SPLIT[sp]=="fit" and (int(digest[:8],16)+j)%2==0 else (al,min(ah,dur))
                rows.append((e,y,three(x,l,h,p,f)));used+=1
            if used:audit["usable_clips"]+=1
        assert rows
        path=work/f"bank-{len(pieces):02d}.npz"
        np.savez(path,E=np.array([r[0] for r in rows]),Y=np.array([r[1] for r in rows]),S=np.full(len(rows),sp),X=np.stack([r[2] for r in rows]))
        pieces.append(path)
        print("B_PROGRESS",json.dumps(dict(speakers=len(pieces),positions=len(rows),scanned=audit["attempted"])),flush=True)
    data=[]
    for path in pieces:
        with np.load(path,allow_pickle=False) as d:data.append({k:d[k] for k in d.files})
    z={k:np.concatenate([d[k] for d in data]) for k in data[0]}
    part=np.array([SPLIT[s] for s in z["S"]]);indices=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    print("B_BANK",json.dumps(dict(audit=audit,positions=list(map(len,indices)),errors=[int((z["E"][i]!=z["Y"][i]).sum()) for i in indices],speakers=[len(set(z["S"][i])) for i in indices],scope="reused L2 dev; three temporal regions, not verified VOT or OTTC")),flush=True)
    return z,indices
class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(n,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.1),nn.Linear(192,96),nn.GELU())
        self.identity=nn.Linear(96,39);self.attr=nn.Linear(96,ATTR.shape[1]);self.expected=nn.Embedding(39,24)
        self.head=nn.Sequential(nn.Linear(120,96),nn.GELU(),nn.Linear(96,39))
        self.det=nn.Linear(120,1)
    def forward(self,x,e):
        z=self.shared(x);q=torch.cat([z,self.expected(e)],1)
        return self.identity(z),self.head(q),self.det(q).squeeze(1),self.attr(z),F.normalize(z,dim=1)
def predict(net,X,E,ix):
    net.eval();out=[]
    with torch.inference_mode():
        for j in range(0,len(ix),1024):
            i=ix[j:j+1024];e=torch.from_numpy(E[i]).long();_,h,d,_,_=net(torch.from_numpy(X[i]),e)
            p=h.softmax(1);p[torch.arange(len(i)),e]=0
            p=p*d.sigmoid()[:,None];out.append(p.numpy())
    return np.concatenate(out)
def bootstrap(score,exact,truth,S,t):
    rng=np.random.default_rng(762);speakers=np.unique(S);vals=[]
    for _ in range(1000):
        ids=np.concatenate([np.flatnonzero(S==s) for s in rng.choice(speakers,len(speakers),replace=True)])
        m=metrics(score[ids],exact[ids],truth[ids],S[ids],t)
        vals.append([m["precision"] if m["precision"] is not None else np.nan,m["recall"],m["negative_far"]])
    v=np.array(vals);out={}
    for j,k in enumerate(("precision","recall","negative_far")):
        a=v[:,j];a=a[np.isfinite(a)];out[k]=np.quantile(a,[.025,.975]).tolist() if len(a) else None
    return out
def run(z,indices,mode,epochs):
    E,Y,S,X=[z[k] for k in ("E","Y","S","X")];f,c,d=indices
    raw=X[:,:158] if mode=="baseline" else X
    imp=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True).fit(raw[f]);z=imp.transform(raw)
    sc=StandardScaler().fit(z[f]);X=sc.transform(z).clip(-10,10).astype("f")
    torch.manual_seed(762);rng=np.random.default_rng(762)
    net=Net(X.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    attr=torch.tensor(ATTR,dtype=torch.float32)
    for ep in range(epochs):
        net.train();losses=[]
        for st in np.array_split(rng.permutation(f),int(np.ceil(len(f)/256))):
            e=torch.from_numpy(E[st]).long();y=torch.from_numpy(Y[st]).long();q,h,det,a,v=net(torch.from_numpy(X[st]),e);err=(e!=y).float()
            w=torch.where(err>0,2.,1.+2*det.detach().sigmoid()**2)
            loss=F.cross_entropy(h,y)+.4*F.cross_entropy(q,y)+(w*F.binary_cross_entropy_with_logits(det,err,reduction="none")).mean()
            if mode in ("attributes","rival"):
                loss=loss+.35*F.binary_cross_entropy_with_logits(a,attr[y])
            if mode=="rival":
                # Target-specific margin on observed vs canonical phones for real substitutions.
                er=e!=y;idx=torch.arange(len(e))
                if er.any():loss=loss+.4*F.relu(1.+h[idx,e]-h[idx,y])[er].mean()
                clean=~er
                if clean.any():
                    alt=h.clone();alt[idx,e]=-100
                    loss=loss+.3*F.relu(.7+alt.max(1).values-h[idx,e])[clean].mean()
                sim=v@v.T;pos=(y[:,None]==y[None,:])&~torch.eye(len(y),dtype=torch.bool)
                neg=(e[:,None]==e[None,:])&(y[:,None]!=y[None,:])
                if pos.any():loss=loss+.1*(1-sim[pos]).mean()
                if neg.any():loss=loss+.15*F.relu(sim[neg]-.2).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step();losses.append(float(loss.detach()))
        print("B_EPOCH",json.dumps(dict(arm=mode,epoch=ep+1,loss=float(np.mean(losses)))),flush=True)
    p=predict(net,X,E,np.r_[c,d]);score=p.max(1);pred=p.argmax(1)
    cs,ds=np.split(score,[len(c)]);cp,dp=np.split(pred,[len(c)])
    tc=E[c]!=Y[c];td=E[d]!=Y[d];ec=tc&(cp==Y[c]);ed=td&(dp==Y[d])
    gate,front=select(cs,ec,tc,S[c]);t=gate[0] if gate else np.inf
    print("B_RESULT",json.dumps(dict(arm=mode,threshold=gate[0] if gate else None,dev=metrics(ds,ed,td,S[d],t),frontier=metrics(ds,ed,td,S[d],front[0]) if front else None,frontier_speaker_bootstrap=bootstrap(ds,ed,td,S[d],front[0]) if front else None,binary_AP=float(average_precision_score(td,ds)),exact_AP=float(average_precision_score(ed,ds)),release_approved=False)),flush=True)
    # All directional pairs: count real alternatives and clean negatives, not only convenient examples.
    for a,b in PAIRS:
        for k,j in ((IDX[a],IDX[b]),(IDX[b],IDX[a])):
            vv=(E[d]==k);truth=vv&(Y[d]==j);clean=vv&(Y[d]==k)
            print("B_RIVAL",json.dumps(dict(arm=mode,expected=PHONES[k],alternative=PHONES[j],fit_errors=int(((E[f]==k)&(Y[f]==j)).sum()),cal_errors=int(((E[c]==k)&(Y[c]==j)).sum()),dev_errors=int(truth.sum()),dev_clean=int(clean.sum()),correct_top1=int((truth&(dp==j)).sum()),frontier_tp=int((truth&(dp==j)&(ds>=(front[0] if front else np.inf))).sum()))),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--epochs",type=int,default=12);a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);z,indices=collect(a.work)
    for mode in ("baseline","three_region","attributes","rival"):run(z,indices,mode,a.epochs)
if __name__=="__main__":main()
