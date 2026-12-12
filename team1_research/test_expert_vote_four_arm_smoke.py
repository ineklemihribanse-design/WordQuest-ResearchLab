"""Four-arm end-to-end synthetic smoke before any real GPU allocation."""
import numpy as np
import torch
from expert_vote_training_v2 import train

def main():
    torch.set_num_threads(1)
    rng=np.random.default_rng(762)
    rows={}
    for part,n in [('fit',128),('cal',96),('dev',96)]:
        rs=[]
        for i in range(n):
            y=np.array([[1,0,0],[.6,.2,.2],[0,.4,.6],[0,0,1],[.2,.4,.4]][i%5],dtype='f')
            x=rng.normal(size=12).astype('f');x[0]+=4*y[0]
            rs.append((part+str(i%8),i%39,y,float(2*(1-y[0])),None if i%17==0 else x))
        rows[part]=rs
    result=train(rows,torch.device('cpu'),2)
    assert [r['arm'] for r in result]==['average_hard','five_vote_soft','five_vote_tail','global_hard_negative_rank']
    assert all(r['status']=='completed' and r['release_approved'] is False for r in result)
    for r in result:
        for p in ('cal','dev'):
            for policy in ('strict','frontier'):
                a=r[p+'_'+policy+'_audit']
                assert a['total']['slots']==len(rows[p]) and a['total']['coverage']<len(rows[p])
                assert a['release_eligible'] is False and a['exact_identity_evaluated'] is False
    print('FOUR_ARM_SMOKE_OK synthetic only; no real speech quality claim',flush=True)

if __name__=='__main__':main()
