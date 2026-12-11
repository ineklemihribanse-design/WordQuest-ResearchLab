"""Joint bottleneck decomposition, not new training.
Same fixed L2-ARCTIC research subset and frozen HuBERT.
Separate candidate generation, detection and identity oracle ceilings.
No speaker/audio or weights exported; noncommercial research only."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from diagnosis_bottleneck_boundary_v1 import collect,emit
from learner_boundary_experts import PHONES,SPLIT
from decisionlab_score_audit import choose,stats
def run(rows):
    S=np.asarray([r[0] for r in rows]);E=np.asarray([r[1] for r in rows]);Y=np.asarray([r[2] for r in rows]);part=np.asarray([SPLIT[s] for s in S]);err=E!=Y;clean=~err
    f,c,d=[np.flatnonzero(part==k) for k in ("fit","cal","dev")]
    score=np.full(len(rows),-np.inf);rank=np.full(len(rows),40);best=np.full(len(rows),-1)
    for i,r in enumerate(rows):
        p=r[3]
        if p is None:continue
        rivals=np.argsort(-p,kind="stable");rivals=rivals[rivals!=E[i]]
        best[i]=rivals[0]
        score[i]=float(np.log(max(p[best[i]],1e-12))-np.log(max(p[E[i]],1e-12)))
        if err[i]:rank[i]=int(np.flatnonzero(rivals==Y[i])[0])+1
    # Oracle labels used only to quantify hypothetical ceilings, never a product score.
    variants={"baseline_exact":err&(best==Y),"perfect_identity_top5":err&(rank<=5),"perfect_identity_unrestricted":err}
    for name,exact in variants.items():
        gate,front=choose(score[c],exact[c],err[c],clean[c],S[c])
        dev=stats(score[d],exact[d],err[d],clean[d],S[d],front[0]) if front else None
        emit("DECOMPOSE",arm=name,oracle=name!="baseline_exact",calibration_strict=gate,calibration_frontier=front,development_frontier=dev,release_eligible=False)
    # Perfect detector cannot exceed candidate coverage; no thresholds or false alert claim.
    ev=d[err[d]]
    emit("CEILINGS",dev_errors=len(ev),best=int((rank[ev]==1).sum()),top3=int((rank[ev]<=3).sum()),top5=int((rank[ev]<=5).sum()),outside5=int((rank[ev]>5).sum()),no_window=int((rank[ev]==40).sum()),release_eligible=False)
    # Rank directions by calibration error count only, not dev outcome.
    pair_counts=collections.Counter((int(E[i]),int(Y[i])) for i in c if err[i])
    for (e,y),count in pair_counts.most_common(20):
        ff=f[(E[f]==e)&(Y[f]==y)];dd=d[(E[d]==e)&(Y[d]==y)]
        emit("DIRECTION",expected=PHONES[e],observed=PHONES[y],fit_errors=len(ff),cal_errors=count,dev_errors=len(dd),dev_clean_expected=int(((E[d]==e)&clean[d]).sum()),dev_top1=int((rank[dd]==1).sum()),dev_top3=int((rank[dd]<=3).sum()),dev_top5=int((rank[dd]<=5).sum()),release_eligible=False)
    emit("DECOMPOSE_TERMINAL",scope="oracle counterfactuals, calibration selected cutoffs, reused L2 development; substitutions only, no independent acceptance or deployment",release_eligible=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--per-speaker",type=int,default=20);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True);run(collect(a.work,a.per_speaker))
