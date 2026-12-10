"""Read-only release preparation audit for a fixed research APK, never a publisher.
Metadata checks are not byte verification, device acceptance, or product authorization.
No model downloads, APK builds, private dataset reads, release writes or signing secrets.
"""
import datetime,json,os,unittest,urllib.request
REPO='ineklemihribanse-design/WordQuest-ResearchLab'
SOURCE='d7f2ce1fe31e1d98b6a0f6de5125a90f44ad8828'
BUILD=48623317066
PACK=48623317123
ARTIFACT=16442597979
DIGEST='sha256:0a985f055c3bf254a2fc6423532b56ce26aae325bcff05dcdcf49761ee1c6efb'
REQUIRED_BUILD_STEPS=(
    'Fetch pinned Sherpa Android static-runtime AAR',
    'Compile Android sources and run JVM audio tests before model download',
    'Verify actual ONNX head and tokenizer, or export exact checkpoint',
    'Install Android SDK and build independent debug APK',
    'Inspect signed APK and pin source/model information',
)
def api(path):
    assert path.startswith('/actions/runs/')
    url='https://api.github.com/repos/'+REPO+path
    token=os.environ.get('GH_TOKEN','')
    headers={'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28','User-Agent':'team2-readonly-preflight'}
    if token:headers['Authorization']='Bearer '+token
    req=urllib.request.Request(url,headers=headers)
    with urllib.request.urlopen(req,timeout=30) as response:
        assert response.geturl()==url
        raw=response.read(4*1024**2+1)
        assert len(raw)<=4*1024**2
    return json.loads(raw)
def run_ok(r,expected):
    return r.get('id')==expected and r.get('head_sha')==SOURCE and r.get('status')=='completed' and r.get('conclusion')=='success'
def steps_ok(job,required):
    steps={s['name']:s.get('conclusion') for s in job.get('steps',[])}
    return job.get('status')=='completed' and job.get('conclusion')=='success' and all(steps.get(n)=='success' for n in required)
def artifact_ok(a,now):
    try:
        exp=datetime.datetime.fromisoformat(a['expires_at'].replace('Z','+00:00'))
        return (a.get('id')==ARTIFACT and a.get('name')=='SpeechLab-Lena-Lab-TEST-APK'
            and a.get('digest')==DIGEST and a.get('expired') is False and exp>now
            and a.get('size_in_bytes')==715464784)
    except (KeyError,TypeError,ValueError):return False
class Tests(unittest.TestCase):
    def test_wrong_source(self):
        self.assertFalse(run_ok(dict(id=BUILD,head_sha='other',status='completed',conclusion='success'),BUILD))
    def test_failed_step(self):
        self.assertFalse(steps_ok(dict(status='completed',conclusion='success',steps=[dict(name='x',conclusion='skipped')]),('x',)))
    def test_expired_artifact(self):
        a=dict(id=ARTIFACT,name='SpeechLab-Lena-Lab-TEST-APK',digest=DIGEST,expired=False,expires_at='2026-01-01T00:00:00Z',size_in_bytes=715464784)
        self.assertFalse(artifact_ok(a,datetime.datetime(2026,12,10,tzinfo=datetime.timezone.utc)))
    def test_positive_metadata(self):
        self.assertTrue(run_ok(dict(id=BUILD,head_sha=SOURCE,status='completed',conclusion='success'),BUILD))
        self.assertTrue(steps_ok(dict(status='completed',conclusion='success',steps=[dict(name='x',conclusion='success')]),('x',)))
def audit():
    build=api('/actions/runs/'+str(BUILD));pack=api('/actions/runs/'+str(PACK))
    bj=api('/actions/runs/'+str(BUILD)+'/jobs');pj=api('/actions/runs/'+str(PACK)+'/jobs')
    a=api('/actions/runs/'+str(BUILD)+'/artifacts')
    now=datetime.datetime.now(datetime.timezone.utc)
    checks={
        'fixed_source_build':run_ok(build,BUILD),
        'build_steps':any(j.get('name')=='build' and steps_ok(j,REQUIRED_BUILD_STEPS) for j in bj['jobs']),
        'fixed_source_private_pack':run_ok(pack,PACK),
        'private_pack_step':any(j.get('name')=='private-pack' and steps_ok(j,('Prepare verified private import archive',)) for j in pj['jobs']),
        'artifact_metadata':any(artifact_ok(x,now) for x in a['artifacts']),
    }
    blockers={
        'physical_device_acceptance':'pending: exact debug APK and imported private model on target hardware',
        'independent_learner_validation':'pending: no publication claim from development cohorts',
        'grammar_correction_quality':'pending: V8/V9 did not pass',
        'release_rights_review':'pending: verify redistribution of every bundled model, voice, tokenizer and library',
        'package_size_latency_memory':'pending: current research APK approx 683 MiB, no device budget validated',
        'production_signing_and_owner_approval':'pending: debug signer only; no approval',
    }
    report=dict(schema=1,source_commit=SOURCE,build_run=BUILD,private_pack_run=PACK,artifact_id=ARTIFACT,artifact_digest=DIGEST,checks=checks,technical_metadata_pass=all(checks.values()),blockers=blockers,release_eligible=False,scope='metadata only; no artifact byte verification or device test performed by this audit')
    print(json.dumps(report,indent=2,sort_keys=True))
    if not all(checks.values()):raise SystemExit(1)
if __name__=='__main__':
    if not unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    audit()
