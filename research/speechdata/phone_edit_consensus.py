"""Accent-independent, conservative phoneme edit alignment.

This module compares an observed phone hypothesis with accepted reference
variants. It is NOT an acoustic detector. No hypothesis is called a verified
pronunciation error here; downstream calibrated acoustic evidence is required.
Run: python research/speechdata/phone_edit_consensus.py
"""
from dataclasses import dataclass
import unittest

MAX_PHONES = 160

@dataclass(frozen=True)
class Edit:
    kind: str
    reference_index: int
    observed_index: int
    expected: str | None
    observed: str | None

def _seq(x):
    if isinstance(x, str):
        raise ValueError("pass token sequences, not strings")
    x = tuple(x)
    if len(x) > MAX_PHONES or any(not isinstance(p, str) or not p.strip() for p in x):
        raise ValueError("invalid phone sequence")
    return x

def align(reference, observed):
    """Return edit cost and only edits present on EVERY optimal alignment.

    Count optimal paths exactly with Python integers. An edge is mandatory
    iff the number of shortest paths through that edge equals the total.
    Ambiguous repeated-phone placements therefore do not become diagnoses.
    """
    a, b = _seq(reference), _seq(observed)
    n, m = len(a), len(b)
    inf = n+m+1
    f = [[inf]*(m+1) for _ in range(n+1)]
    fc = [[0]*(m+1) for _ in range(n+1)]
    g = [[inf]*(m+1) for _ in range(n+1)]
    gc = [[0]*(m+1) for _ in range(n+1)]
    def edges(i,j):
        if i<n and j<m:
            yield i+1,j+1,int(a[i]!=b[j]),Edit("match" if a[i]==b[j] else "substitution",i,j,a[i],b[j])
        if i<n:
            yield i+1,j,1,Edit("deletion",i,j,a[i],None)
        if j<m:
            yield i,j+1,1,Edit("insertion",i,j,None,b[j])
    f[0][0]=0;fc[0][0]=1
    for i in range(n+1):
        for j in range(m+1):
            for ii,jj,w,e in edges(i,j):
                d=f[i][j]+w
                if d<f[ii][jj]:
                    f[ii][jj]=d;fc[ii][jj]=fc[i][j]
                elif d==f[ii][jj]:
                    fc[ii][jj]+=fc[i][j]
    g[n][m]=0;gc[n][m]=1
    for i in range(n,-1,-1):
        for j in range(m,-1,-1):
            for ii,jj,w,e in edges(i,j):
                d=g[ii][jj]+w
                if d<g[i][j]:
                    g[i][j]=d;gc[i][j]=gc[ii][jj]
                elif d==g[i][j]:
                    gc[i][j]+=gc[ii][jj]
    best=f[n][m];paths=fc[n][m];mandatory=[]
    assert paths==gc[0][0] and best==g[0][0] and paths>0
    for i in range(n+1):
        for j in range(m+1):
            for ii,jj,w,e in edges(i,j):
                if w and f[i][j]+w+g[ii][jj]==best and fc[i][j]*gc[ii][jj]==paths:
                    mandatory.append(e)
    return {"cost":best,"optimal_paths":paths,"mandatory_edits":tuple(mandatory),"unresolved_edits":best-len(mandatory)}

def compare_variants(variants, observed):
    """Never flag an edit if any accepted reference exactly matches.

    When multiple equally close references exist, abstain from position-level
    diagnosis rather than falsely equating positions across different variants.
    Empty observed output is unassessable, not automatic mass deletion.
    """
    b=_seq(observed)
    refs=list(dict.fromkeys(_seq(x) for x in variants))
    if not refs or any(not x for x in refs) or len(refs)>32:
        raise ValueError("need 1..32 nonempty accepted variants")
    if not b or any(x in {"<unknown>","[?]","<unk>"} for x in b):
        return {"status":"unassessable","edits":(),"cost":None}
    reports=[align(a,b) for a in refs]
    best=min(r["cost"] for r in reports)
    if best==0:
        return {"status":"reference_compatible","edits":(),"cost":0}
    candidates=[r for r in reports if r["cost"]==best]
    if len(candidates)!=1:
        return {"status":"ambiguous_reference","edits":(),"cost":best}
    r=candidates[0]
    return {"status":"hypotheses_only" if not r["unresolved_edits"] else "partially_ambiguous","edits":r["mandatory_edits"],"cost":best,"unresolved_edits":r["unresolved_edits"]}

class Test(unittest.TestCase):
    def test_substitution(self):
        self.assertEqual(align(("ʃ","ɪ","p"),("ʃ","i","p"))["mandatory_edits"],(Edit("substitution",1,1,"ɪ","i"),))
    def test_deletion(self):
        self.assertEqual(align(("s","t","ɑ","p"),("s","ɑ","p"))["mandatory_edits"],(Edit("deletion",1,1,"t",None),))
    def test_insertion(self):
        self.assertEqual(align(("s","ɑ","p"),("s","t","ɑ","p"))["mandatory_edits"],(Edit("insertion",1,1,None,"t"),))
    def test_repeated(self):
        r=align(("t","t"),("t",))
        self.assertEqual((r["cost"],r["optimal_paths"],r["mandatory_edits"],r["unresolved_edits"]),(1,2,(),1))
    def test_repeated_insertion(self):
        self.assertEqual(align(("t",),("t","t"))["mandatory_edits"],())
    def test_variant(self):
        self.assertEqual(compare_variants([("r","ɑ"),("r","ɔ")],("r","ɔ"))["status"],"reference_compatible")
    def test_tied_variants(self):
        self.assertEqual(compare_variants([("t","ɑ"),("d","ɑ")],("s","ɑ"))["status"],"ambiguous_reference")
    def test_missing(self):
        self.assertEqual(compare_variants([("t",)],())["status"],"unassessable")
        self.assertEqual(compare_variants([("t",)],("<unknown>",))["status"],"unassessable")
    def test_bounds(self):
        with self.assertRaises(ValueError):align(["t"]*161,["t"])
    def test_ambiguous_order(self):
        r=align(("t","s"),("s","t"))
        self.assertEqual(r["mandatory_edits"],())
        self.assertEqual(r["unresolved_edits"],2)

if __name__=="__main__":
    unittest.main()
