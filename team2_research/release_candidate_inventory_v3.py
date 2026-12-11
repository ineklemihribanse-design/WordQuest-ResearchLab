"""Read-only Team2 release candidate inventory. Checks historical job metadata
and current source regressions separately. No APK, distribution, keys, or paid API.
A successful workflow is evidence that an experiment ran, not product acceptance."""
import json,os,re,subprocess,unittest
from release_preflight import api
from qualitylab_acceptance_v2 import report as quality_report

# Recorded metrics are from actual historical logs, not inferred from CI success.
CANDIDATES=[
 dict(engine='lena-dialogue',candidate='Qwen3-0.6B Q8',run=48755631779,job=149882216268,metric='13/16 authored context probes; P95 1056 ms',disposition='research_primary',blocker='independent teaching grade and real live integration'),
 dict(engine='lena-dialogue-fallback',candidate='Qwen3-1.7B Q4_K_M',run=48755631779,job=149882215900,metric='13/16 authored context probes; P95 2176 ms',disposition='research_comparison',blocker='quality advantage and resource budget not established'),
 dict(engine='lena-nano',candidate='Olmicro 275M adapted',run=48753399309,job=149874586381,metric='34/49 heldout lexical probes; 49/49 identical after FP16 reload; 551 MB',disposition='research_comparison',blocker='temporary weights only; export, quantization and device test'),
 dict(engine='lena-knowledge-recall',candidate='Knowledge V2 / Recall Adapt V2',run=48753399309,job=149874586209,metric='64/64 stored-rule matches, 8/8 memory tests',disposition='research_primary',blocker='teacher approval, Android identity and encrypted storage'),
 dict(engine='lena-voice',candidate='Pocket 2M ReFL',run=48752490322,job=149871472258,metric='23/23 technically completed; P95 1171 ms paired cascade, concepts 10/23',disposition='research_primary',blocker='speech quality, licensing, device latency and exact weights'),
 dict(engine='lena-voice-quality',candidate='Pocket 7M ReFL',run=48733204875,job=149807233586,metric='200 prompts; ASR proxy WER 3.75%',disposition='research_comparison',blocker='blind listening, exact voice rights and device performance'),
 dict(engine='speechlab-asr',candidate='Cohere Nano + Zipformer confidence V2',run=48752490322,job=149871472842,metric='selected WER 5.58% at 53.33% coverage',disposition='research_primary',blocker='independent Turkish learner cohort, mobile export, actual latency and phoneme validation'),
 dict(engine='grammarlab',candidate='EditRank V12',run=48747920086,job=149856125901,metric='frontier precision 80.28%, recall 31.06%; strict gate failed',disposition='blocked_quality',blocker='precision >=95%, recall >=40%, independent valid-text preservation'),
 dict(engine='lena-flow',candidate='near-end V3',run=48747920086,job=149856126605,metric='synthetic P95 380 ms, timely recall 79.32%',disposition='blocked_quality',blocker='physical P95 <=150 ms, full duplex and room echo tests'),
 dict(engine='lena-connect',candidate='User-owned provider + public search',run=48759589986,job=149895756571,metric='23/23 synthetic contract tests',disposition='research_primary',blocker='host API setting/credential integration and verified grounded answers'),
 dict(engine='lena-connect-public',candidate='Wikipedia adapter',run=48759589986,job=149895898593,metric='one live query, 267 ms, three links',disposition='research_primary',blocker='general sources and verified claim-level evidence'),
 dict(engine='portable-runtime',candidate='Combined lab preflight',run=48753712822,job=149875642366,metric='1000 synthetic race trials; zero late writes or acknowledgement',disposition='research_primary',blocker='no physical audio or latest APK acceptance'),
]
def job_matches(c,run,job):
    return (run.get('id')==c['run'] and run.get('status')=='completed'
        and job.get('id')==c['job'] and job.get('run_id')==c['run']
        and job.get('status')=='completed' and job.get('conclusion')=='success')
def audit():
    source=os.environ['GITHUB_SHA']
    assert re.fullmatch(r'[0-9a-f]{40}',source)
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==source
    runs={}
    for c in CANDIDATES:
        if c['run'] not in runs:
            run=api('/actions/runs/'+str(c['run']))
            assert re.fullmatch(r'[0-9a-f]{40}',run['head_sha'])
            # Source lineage is necessary, not proof of unchanged behavior.
            subprocess.run(['git','merge-base','--is-ancestor',run['head_sha'],source],check=True)
            jobs=api('/actions/runs/'+str(c['run'])+'/jobs?per_page=100')['jobs']
            runs[c['run']]=(run,jobs)
    inventory=[]
    for c in CANDIDATES:
        run,jobs=runs[c['run']]
        verified=any(job_matches(c,run,j) for j in jobs)
        inventory.append(dict(**c,source_revision=run['head_sha'],historical_job_verified=verified,distribution_approved=False))
    q=quality_report()
    result=dict(experiment='team2_release_inventory_v3',source=source,
        historical_jobs_verified=sum(x['historical_job_verified'] for x in inventory),
        historical_jobs_total=len(inventory),candidate_inventory=inventory,
        acceptance_counts=q['counts'],accepted_count=q['accepted_count'],
        criteria_count=q['criteria_count'],release_eligible=False,owner_api_required=False,
        apk_built=False,paid_api_requests=0,
        blockers=['integrated Android install and physical audio tests','independent learner and teacher acceptance','production model pack rights and signing','host BYOK credential protection and real provider transport','grounded internet dialogue','grammar and barge-in quality gates','owner release authorization'],
        scope='metadata lineage plus current portable regressions; no inference rerun for historical metrics, no binary or production validation')
    print(json.dumps(result,indent=2),flush=True)
    if not all(x['historical_job_verified'] for x in inventory):raise SystemExit(1)
class Tests(unittest.TestCase):
    def test_candidate_ids(self):self.assertEqual(len({c['engine'] for c in CANDIDATES}),len(CANDIDATES))
    def test_failed_job(self):
        c=CANDIDATES[0];r=dict(id=c['run'],status='completed');j=dict(id=c['job'],run_id=c['run'],status='completed',conclusion='failure')
        self.assertFalse(job_matches(c,r,j));j['conclusion']='success';self.assertTrue(job_matches(c,r,j));j['run_id']=0;self.assertFalse(job_matches(c,r,j))
    def test_gate(self):
        self.assertEqual(quality_report()['criteria_count'],48)
        self.assertFalse(quality_report()['release_eligible'])
        self.assertEqual(quality_report()['accepted_count'],0)
    def test_blocked(self):
        for engine in ('grammarlab','lena-flow'):self.assertEqual(next(c['disposition'] for c in CANDIDATES if c['engine']==engine),'blocked_quality')
if __name__=='__main__':
    assert unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()
    audit()
