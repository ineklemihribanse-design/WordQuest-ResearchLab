"""Fit-only hard-negative mining for majority-error detection (research)."""
import math
import torch
from torch.nn import functional as F


def strata(votes):
    if votes.ndim != 2 or votes.shape[1] != 3 or not torch.isfinite(votes).all():
        raise ValueError('invalid votes')
    counts = (votes * 5).round()
    if (votes < 0).any() or not torch.allclose(votes * 5, counts, atol=1e-5, rtol=0) or not (counts.sum(1) == 5).all():
        raise ValueError('five votes required')
    bad = counts[:, 0]
    return bad >= 3, bad == 0, (bad == 0) & (counts[:, 1] > 0), (bad > 0) & (bad < 3)


def mine(logits, votes, fraction=.01, minimum=32):
    """Select hard fit-only negatives separately, preserving accent protection."""
    positive, clean, accent, disputed = strata(votes)
    if logits.shape != positive.shape or not torch.isfinite(logits).all() or not 0 < fraction <= 1 or minimum < 1:
        raise ValueError('invalid mining input')
    parts = []
    for mask in (clean, accent, disputed):
        ids = torch.where(mask)[0]
        if len(ids):
            k = min(len(ids), max(minimum, math.ceil(fraction * len(ids))))
            parts.append(ids[torch.topk(logits.detach()[ids], k).indices])
    return torch.cat(parts).unique() if parts else torch.empty(0, dtype=torch.long, device=logits.device)


def objective(logits, votes, hard_logits=None, margin=1.):
    positive, clean, accent, disputed = strata(votes)
    if logits.shape != positive.shape or not torch.isfinite(logits).all():
        raise ValueError('invalid logits')
    # Majority-error labels match the detector's evaluation target. Disputed
    # negatives remain negative for precision, but receive a smaller BCE weight.
    weights = torch.where(positive, 4., torch.where(accent, 2., torch.where(disputed, .5, 1.)))
    loss = (weights * F.binary_cross_entropy_with_logits(logits, positive.float(), reduction='none')).sum() / weights.sum()
    if hard_logits is not None:
        if hard_logits.ndim != 1 or not torch.isfinite(hard_logits).all():
            raise ValueError('invalid hard negatives')
        if positive.any() and hard_logits.numel():
            loss = loss + .5 * F.softplus(hard_logits[None, :] - logits[positive, None] + margin).mean()
    return loss


if __name__ == '__main__':
    import unittest
    class Tests(unittest.TestCase):
        def setUp(self):
            self.v = torch.tensor([[.6,.2,.2],[0,.2,.8],[0,0,1.],[.2,.4,.4],[1.,0,0.]])
        def test_strata(self):
            self.assertEqual([int(x.sum()) for x in strata(self.v)], [2,2,1,1])
        def test_mine(self):
            ids = mine(torch.tensor([10.,2.,3.,4.,11.]),self.v,minimum=1)
            self.assertEqual(ids.tolist(),[1,2,3])
        def test_gradient(self):
            z=torch.zeros(5,requires_grad=True); h=z[1:4]; objective(z,self.v,h).backward()
            self.assertTrue((z.grad[[0,4]]<0).all());self.assertTrue((z.grad[1:4]>0).all())
        def test_invalid_vote(self):
            with self.assertRaises(ValueError): strata(torch.tensor([[.7,.3,0.]]))
        def test_empty_hard(self):
            self.assertTrue(torch.isfinite(objective(torch.zeros(5),self.v,torch.empty(0))))
        def test_training(self):
            # Synthetic separable features: execution smoke, not speech quality.
            torch.manual_seed(762); x=torch.tensor([[2.],[-2.],[-1.],[-.5],[3.]])
            m=torch.nn.Linear(1,1); opt=torch.optim.SGD(m.parameters(),lr=.1)
            def logits():return m(x).squeeze(1)
            start=float(objective(logits(),self.v).detach())
            for _ in range(50):
                q=logits();ids=mine(q,self.v,minimum=1);loss=objective(q,self.v,q[ids]);opt.zero_grad();loss.backward();opt.step()
            self.assertLess(float(objective(logits(),self.v).detach()),start)
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
