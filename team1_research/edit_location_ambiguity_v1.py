"""Sequence-only edit location ambiguity on natural annotated research data.
All minimum unit-cost alignments, not acoustic inference or a product policy.
Only aggregate counts; no recordings, raw sequences, speaker IDs or weights.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import unittest
import urllib.parse
import urllib.request


def alignment_events(reference, observed):
    """Return distance, possible and mandatory edit keys over all optimal paths.
    Keys are (type, reference slot or gap, observed phone or None).
    Repeated identical insertions in one gap share one key; this is presence,
    not an ordered multi-insertion count. Phone IDs must be hashable integers.
    """
    a, b = tuple(reference), tuple(observed)
    n, m = len(a), len(b)
    if max(n, m) > 256 or any(type(p) is not int or not 0 <= p < 39 for p in a+b):
        raise ValueError('invalid phone sequence')
    # DAG dynamic programming; every optimal predecessor contributes. Union
    # identifies events present in any optimal path; intersection in every path.
    dist = [[0]*(m+1) for _ in range(n+1)]
    possible = [[set() for _ in range(m+1)] for _ in range(n+1)]
    mandatory = [[set() for _ in range(m+1)] for _ in range(n+1)]
    for i in range(n+1):
        for j in range(m+1):
            if i == j == 0: continue
            edges = []
            if i and j:
                match = a[i-1] == b[j-1]
                edges.append((i-1,j-1,int(not match),None if match else ('sub',i-1,b[j-1])))
            if i: edges.append((i-1,j,1,('del',i-1,None)))
            if j: edges.append((i,j-1,1,('ins',i,b[j-1])))
            best = min(dist[x][y]+cost for x,y,cost,_ in edges)
            dist[i][j] = best
            common = None
            for x,y,cost,event in edges:
                if dist[x][y]+cost != best: continue
                extra = set() if event is None else {event}
                possible[i][j].update(possible[x][y] | extra)
                necessary = mandatory[x][y] | extra
                common = necessary if common is None else common & necessary
            mandatory[i][j] = common
    return dist[n][m], possible[n][m], mandatory[n][m]


def annotated_sequence(rows):
    """Convert known expert events; exclude whole clips with unknown notation."""
    ref=[]; obs=[]; events=[]; gap_counts=collections.Counter()
    for _,e,y,kind,*_ in rows:
        if kind=='insertion' and 0<=y<39:
            events.append(('ins',len(ref),y)); gap_counts[len(ref)]+=1; obs.append(y)
        elif kind=='none' and 0<=e<39 and y==e:
            ref.append(e); obs.append(y)
        elif kind=='substitution' and 0<=e<39 and 0<=y<39 and e!=y:
            events.append(('sub',len(ref),y)); ref.append(e); obs.append(y)
        elif kind=='deletion' and 0<=e<39:
            events.append(('del',len(ref),None)); ref.append(e)
        else: return None
    if not ref or max(len(ref),len(obs))>256: return None
    return ref,obs,events,gap_counts


def audit_clip(gold, auto):
    z=annotated_sequence(gold)
    if z is None: return None
    ref,obs,events,gaps=z
    if [r[1] for r in auto]!=ref: return None
    distance,possible,mandatory=alignment_events(ref,obs)
    out=collections.Counter(clips=1,expert_edits=len(events),unit_distance=distance,
                            nonminimal_clips=int(distance!=len(events)))
    for key in events:
        kind,slot,_=key
        if kind=='ins' and gaps[slot]>1:
            out['ins_multi_phone_events_excluded']+=1
            continue
        out[kind+'_events']+=1
        state='mandatory' if key in mandatory else 'ambiguous' if key in possible else 'not_optimal'
        out[kind+'_'+state]+=1
    return out


def run(work,cap):
    from learner_boundary_experts import PIN,MIRROR,SPLIT,parse
    tree=work/'tree';tree.mkdir()
    subprocess.run(['git','init','-q',str(tree)],check=True)
    subprocess.run(['git','-C',str(tree),'fetch','--depth=1','--filter=blob:none',MIRROR,PIN],check=True,timeout=300)
    assert subprocess.check_output(['git','-C',str(tree),'rev-parse','FETCH_HEAD'],text=True).strip()==PIN
    paths=set(subprocess.check_output(['git','-C',str(tree),'ls-tree','-r','--name-only','FETCH_HEAD'],text=True).splitlines())
    selected=[]
    for sp in sorted(SPLIT):
        matches=[]
        for q in sorted(paths):
            p=Path(q)
            if p.suffix.lower()!='.textgrid' or p.parent.name!='annotation' or p.parent.parent.name!=sp:continue
            a=str(p.parent.parent/'textgrid'/p.name); w=str(p.parent.parent/'wav'/(p.stem+'.wav'))
            if a in paths and w in paths:matches.append((q,a,sp))
        matches.sort(key=lambda r:hashlib.sha256(('public-boundary-v1:'+r[0]).encode()).digest())
        if len(matches)<cap:raise ValueError('missing corpus pairs')
        selected.extend(matches[:cap])
    base='https://raw.githubusercontent.com/tienanhdev1401/l2arctic_data/'+PIN+'/'
    def read(path):
        for attempt in range(3):
            try:
                with urllib.request.urlopen(base+urllib.parse.quote(path),timeout=45) as f: data=f.read(1_000_001)
                if not 0<len(data)<=1_000_000:raise ValueError('annotation size')
                return parse(data.decode('utf-8-sig'))
            except Exception:
                if attempt==2:raise
    def process(item):
        g,a,sp=item; result=audit_clip(read(g),read(a))
        return SPLIT[sp],result
    totals=collections.defaultdict(collections.Counter)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for part,result in pool.map(process,selected):
            totals[part]['attempted']+=1
            if result is None: totals[part]['unresolved_clips']+=1
            else: totals[part].update(result)
    for part in ('fit','cal','dev'):
        d=totals[part]
        for k in ('sub','del','ins'):
            assert d[k+'_events']==sum(d[k+'_'+s] for s in ('mandatory','ambiguous','not_optimal'))
        print('EDIT_LOCATION_AUDIT',json.dumps(dict(split=part,counts=dict(d),scope='unit-cost sequence alignment, natural expert annotation, not model performance',release_eligible=False)),flush=True)
    print('EDIT_LOCATION_TERMINAL',json.dumps(dict(attempted=len(selected),pin=PIN,scope='reused L2-ARCTIC CC BY-NC research; known notation only; no audio downloaded; sequence-only ambiguity is not an acoustic upper bound',release_eligible=False)),flush=True)


class Tests(unittest.TestCase):
    def test_clean(self): self.assertEqual(alignment_events([1,2],[1,2]),(0,set(),set()))
    def test_unique_sub(self): self.assertEqual(alignment_events([1,2],[1,3]),(1,{('sub',1,3)},{('sub',1,3)}))
    def test_repeated_del(self): self.assertEqual(alignment_events([1,1],[1]),(1,{('del',0,None),('del',1,None)},set()))
    def test_repeated_ins(self): self.assertEqual(alignment_events([1],[1,1]),(1,{('ins',0,1),('ins',1,1)},set()))
    def test_unique_ins(self): self.assertEqual(alignment_events([1,2],[1,3,2]),(1,{('ins',1,3)},{('ins',1,3)}))
    def test_empty(self): self.assertEqual(alignment_events([],[1]),(1,{('ins',0,1)},{('ins',0,1)}))
    def test_invalid(self):
        with self.assertRaises(ValueError): alignment_events([40],[1])
    def test_annotation(self):
        g=[('AA',0,0,'none'),('AA',0,-1,'deletion')]; a=[('AA',0,0,'none')]*2
        self.assertEqual(audit_clip(g,a)['del_ambiguous'],1)
    def test_unknown(self): self.assertIsNone(annotated_sequence([('X',-1,-1,'unknown')]))
    def test_multi_ins(self):
        g=[('AA',0,0,'none'),('SIL',-1,1,'insertion'),('SIL',-1,2,'insertion')]
        self.assertEqual(audit_clip(g,[('AA',0,0,'none')])['ins_multi_phone_events_excluded'],2)
    def test_nonminimal(self):
        g=[('AA',0,-1,'deletion'),('SIL',-1,0,'insertion')]
        self.assertEqual(audit_clip(g,[('AA',0,0,'none')])['nonminimal_clips'],1)
    def test_bruteforce(self):
        import itertools
        def paths(a,b,i=0,j=0):
            if i==len(a) and j==len(b): return [(0,set())]
            edges=[]
            if i<len(a) and j<len(b):edges.append((i+1,j+1,None if a[i]==b[j] else ('sub',i,b[j])))
            if i<len(a):edges.append((i+1,j,('del',i,None)))
            if j<len(b):edges.append((i,j+1,('ins',i,b[j])))
            return [(c+int(e is not None),s|({e} if e else set())) for x,y,e in edges for c,s in paths(a,b,x,y)]
        for a in itertools.product(range(2),repeat=3):
            for b in itertools.product(range(2),repeat=2):
                p=paths(a,b);d=min(c for c,_ in p);best=[s for c,s in p if c==d]
                self.assertEqual(alignment_events(a,b),(d,set.union(*best),set.intersection(*best)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path);p.add_argument('--per-speaker',type=int,default=20);a=p.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    if a.work:
        a.work.mkdir(parents=True,exist_ok=True);run(a.work,a.per_speaker)
