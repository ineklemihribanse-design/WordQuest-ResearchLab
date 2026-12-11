"""Joint release-preparation snapshot, read-only evidence, no release authority.
Historical successful jobs mean executed experiments, not passed quality gates."""
import json,unittest,os,subprocess,re
from release_preflight import api
from qualitylab_acceptance_v2 import report as prior
EVIDENCE=[
 ('I01',48871308529,150288228978,'Restored teacher 6/24 vs base 8/24 non-template authored proxy; blocked quality'),
 ('I02',48857126875,150237805288,'144/144 template-based context proxies; non-template generalization failed'),
 ('G03',48857126875,150237804807,'Tagger DeBERTa gate false; candidate oracle 26.98%'),
 ('L02',48857126875,150237805251,'AEC3+VAD simulated P95 360ms, false interruptions 0; gate false'),
 ('L04',48869769727,150282781230,'Path guard dev recall 7.5%, gate false; physical AEC not measured'),
 ('S02',48869535703,150281959374,'Natural learner simulated echo: stable linear DEL FAR 3.27%, shifted 21.85%; no accepted policy'),
 ('S05',48868303335,150277549852,'89/89 synthetic shared and capture contract tests; not diagnosis performance'),
 ('M01',48781006993,None,'9/9 AES-GCM research tests; no Android Keystore or authenticated host'),
 ('R04',48865386414,150267140735,'Joint restored teacher 24/24 reused authored probes, 24 abstentions, 48 discards'),
 ('P02',48871308529,150288229565,'Synthetic XNNPACK FP32 and INT8 runtime block only; no signed mobile pack'),
 ('C03',48781006993,None,'Source-attributed excerpt template; no verified natural conversation'),
]
# A criterion may have research evidence but remain open; none are accepted.
def report():
    d=prior()
    notes={k:(r,j,n) for k,r,j,n in EVIDENCE}
    for c in d['criteria']:
        if c['id'] in notes:
            r,j,n=notes[c['id']]
            c.update(research_run=str(r),evidence_note=n)
        c['accepted']=False
    return dict(**{k:v for k,v in d.items() if k not in ('scope','counts','accepted_count','release_eligible')},
        scope='joint research readiness snapshot; not product certification',counts={s:sum(c['state']==s for c in d['criteria']) for s in ('research','open','device','external')},
        accepted_count=0,release_eligible=False)
def verified(source,entry):
    k,r,j,n=entry
    run=api('/actions/runs/'+str(r))
    assert run['id']==r and re.fullmatch('[a-f0-9]{40}',run['head_sha'])
    subprocess.run(['git','merge-base','--is-ancestor',run['head_sha'],source],check=True)
    if j is None:
        # run-level evidence only, do not pretend individual job provenance.
        ok=run['status']=='completed' and run['conclusion']=='success'
    else:
        jobs=api('/actions/runs/'+str(r)+'/jobs?per_page=100')['jobs']
        ok=any(x['id']==j and x['run_id']==r and x['status']=='completed' and x['conclusion']=='success' for x in jobs)
    return dict(criterion=k,run=r,job=j,source=run['head_sha'],verified=ok,note=n,accepted=False)
class Tests(unittest.TestCase):
    def test_counts(self):
        d=report();self.assertEqual(d['criteria_count'],48);self.assertEqual(sum(d['counts'].values()),48)
    def test_no_release(self):
        d=report();self.assertFalse(d['release_eligible']);self.assertEqual(d['accepted_count'],0);self.assertTrue(all(not c['accepted'] for c in d['criteria']))
    def test_evidence_unique(self):
        ids=[k for k,*_ in EVIDENCE];self.assertEqual(len(ids),len(set(ids)));self.assertTrue(set(ids)<={c['id'] for c in report()['criteria']})
def main():
    assert unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()
    source=os.environ['GITHUB_SHA'];assert re.fullmatch('[a-f0-9]{40}',source)
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==source
    evidence=[verified(source,e) for e in EVIDENCE]
    q=report()
    print(json.dumps(dict(experiment='joint_release_readiness_v4',source=source,criteria=48,counts=q['counts'],accepted=0,
        historical_verified=sum(x['verified'] for x in evidence),historical_total=len(evidence),evidence=evidence,
        release_eligible=False,apk_built=False,blockers=['independent natural learner pronunciation and teacher review','grammar precision and recall','physical duplex and echo alignment','ARM64 whole model runtime, signed pack and device budgets','authenticated BYOK and secure memory','rights and production signing','owner approval']),ensure_ascii=False,indent=2),flush=True)
    assert all(x['verified'] for x in evidence)
if __name__=='__main__':main()
