"""Bounded edit graph, exact CTC scores for concrete sequences.
Not an exact GOP-SF graph marginal or a reproduction of published algorithms.
Candidate edits: substitution, deletion, ordered insertions of 1..3 phones;
two different groups can be edited jointly. No oracle proposals.
"""
import itertools,math
import numpy as np
import torch
from scipy.special import logsumexp
import ctc_posterior_edits as edit
def variant(ref,changes):
    n=len(ref);out=[]
    for j in range(n+1):
        out.extend(k+1 for k in changes.get(n+j,()))
        if j<n:
            v=changes.get(j,(ref[j],))
            if v!=(39,):out.extend(k+1 for k in v)
    return out
def likelihood(lp,seqs,device):
    out=[];T=len(lp);src=torch.tensor(lp,dtype=torch.float32,device=device)
    for st in range(0,len(seqs),64):
        a=seqs[st:st+64];lens=torch.tensor([len(s) for s in a],dtype=torch.long);tgt=torch.tensor([k for s in a for k in s],device=device,dtype=torch.long)
        z=-torch.nn.functional.ctc_loss(src[:,None,:].expand(T,len(a),40).contiguous(),tgt,torch.full((len(a),),T,dtype=torch.long),lens,blank=0,reduction="none",zero_infinity=False)
        out.extend(z.cpu().tolist())
    return np.array(out)
def candidates(lp,ref,device):
    n=len(ref);tok=[v+1 for v in ref];post=edit.posterior(lp,tok,0)
    if post is None:return None
    base,p=post;pool={}
    for j in range(2*n+1):
        if j<n:
            w=p[:,2*j+1];e=ref[j];near=w
        else:
            i=j-n;w=p[:,2*i];near=w.copy()
            if i:near+=.15*p[:,2*i-1]
            if i<n:near+=.15*p[:,2*i+1]
            e=None
        if near.sum()<1e-9:continue
        q=(lp*near[:,None]).sum(0)/near.sum()
        top=[int(k) for k in np.argsort(-q[1:]) if k!=e][:5]
        for k in top:pool[j,(k,)]=(w,near,q)
        if j<n:pool[j,(39,)]=(w,near,q)
        else:
            # ordered pairs/triples include repeated phones; full CTC verifies
            # whether repeated phones can be separated by blank.
            for t in itertools.product(top[:3],repeat=2):pool[j,t]=(w,near,q)
            for t in itertools.product(top[:2],repeat=3):pool[j,t]=(w,near,q)
    keys=list(pool);scores=likelihood(lp,[variant(ref,{j:t}) for j,t in keys],device)-base
    keep=np.isfinite(scores);keys=[k for k,v in zip(keys,keep) if v];scores=scores[keep]
    if not keys:return None
    by={}
    for k,s in zip(keys,scores):
        if k[0] not in by or s>by[k[0]][1]:by[k[0]]=(k,float(s))
    # For each candidate evaluate one best different-group edit, preferably
    # near its position, plus a globally best different-group alternative.
    partner=[];paths=[];owner=[]
    ranked=sorted(by.values(),key=lambda x:x[1],reverse=True)
    for ix,(j,t) in enumerate(keys):
        loc=j if j<n else j-n
        other=[v for v in ranked if v[0][0]!=j]
        near=[v for v in other if abs((v[0][0] if v[0][0]<n else v[0][0]-n)-loc)<=2]
        chosen=[]
        for z in (near[:1]+other[:1]):
            if z[0] not in chosen:chosen.append(z[0])
        for jj,tt in chosen:
            paths.append(variant(ref,{j:t,jj:tt}));owner.append(ix);partner.append(by[jj][1])
    both=likelihood(lp,paths,device)-base if paths else []
    # Contextual conditional gain: L(two edits)-L(other edit), not a
    # sum over graph paths. Max of concrete alternatives.
    conditional=scores.copy();joint=scores.copy()
    for i,z,b in zip(owner,both,partner):
        if np.isfinite(z):conditional[i]=max(conditional[i],z-b);joint[i]=max(joint[i],z)
    return [(j,t,pool[j,t],float(s),float(c),float(z)) for (j,t),s,c,z in zip(keys,scores,conditional,joint)]
def selftest():
    assert variant([0,1],{2:(2,3),1:(39,)})==[3,4,1]
    assert variant([0,1],{3:(4,4),0:(5,)})==[6,5,5,2]
    rng=np.random.default_rng(762);v=rng.normal(size=(18,40));lp=v-logsumexp(v,axis=1,keepdims=True)
    # CPU CTC exact likelihood agrees with reference and retains multi-inserts.
    r=candidates(lp,[0,1],"cpu");assert r and any(j>=2 and len(t)==3 for j,t,*_ in r)
    base=edit.posterior(lp,[1,2],0)[0];assert abs(likelihood(lp,[[1,2]],"cpu")[0]-base)<1e-4
    print("TRI_GRAPH_SELFTEST_OK",flush=True)
