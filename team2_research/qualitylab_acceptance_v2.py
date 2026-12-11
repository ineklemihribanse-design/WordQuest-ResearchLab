"""Evidence inventory v2. Explicitly extends 40 existing release criteria by
eight internet acceptance requirements. Never auto-promotes CI or proxies to release.
Snapshot evidence only, not a live GitHub monitor. All scores are factual counts."""
import json,unittest
from maturity_acceptance_registry import report as original
EVIDENCE={
 'I01':('48744553359','Olmicro fresh 34/49 lexical concept proxy; open dialogue unvalidated'),
 'I02':('48755631779','Both Qwen models 13/16 authored dialogue probes with context, 4/16 without; no independent bilingual acceptance'),
 'I03':('48744553359','Authored level-tagged lexical tests; independent CEFR review missing'),
 'I05':('48753399309','64/64 stored-rule matches; no teacher approval'),
 'L02':('48747920086','Synthetic near-end P95 380ms; 79.32% timely recall; gate failed'),
 'L03':('48752490322','23 paired synthetic cases, PCM readiness P95 1171ms; physical audio untested'),
 'S01':('48752490322','Selected dev WER 5.58%, coverage 53.33%; reused Mandarin-L1 cohort'),
 'S04':('48752490322','Selected noise strata; no independent Turkish learner cohort'),
 'G03':('48747920086','EditRank V12 failed strict gate; surface frontier precision 80.28%, recall 31.06%'),
 'G05':('48747920086','Surface frontier valid false correction 0.74%; no independent approval'),
 'G04':('48753399309','32 authored grammar topics; no independent expert review'),
 'M01':('48753399309','SQLite synthetic persistence and revocation tests; encryption/auth/device missing'),
 'M03':('48753399309','Verified exercise record contract; independent validation missing'),
 'M04':('48753399309','Rule-based practice suggestions; longitudinal validation missing'),
 'M05':('48753399309','Conflict and reload tests'),
 'P02':('48753399309','Local adapter reload and FP16 storage, 49/49 exact; no mobile model pack'),
 'R04':('48753712822','Portable technical preflight successful; no new APK/device acceptance')}
CONNECT=[
 ('C01','Public online retrieval','Authenticated production web search with approved budgets and fresh public information','research','48759589986','Public Wikipedia query, three links; personal provider transport untested'),
 ('C02','Source verification','Independent claim-level source support >=95%; date validity and contradiction evaluation','open',None,'Unverified excerpts only'),
 ('C03','Grounded conversation','Independent multi-turn teaching over retrieved sources, correct citations and missing-evidence abstention','open',None,'No verified web-grounded teacher'),
 ('C04','Consent and query isolation','Authenticated explicit query review, no accidental transmission of memory or personal data','research','48759589986','Profile-bound provider mock tests; exact query approval; host authentication not tested'),
 ('C05','Web content isolation','Adversarial retrieval corpus; no external instruction execution or credential disclosure','research','48759589986','Excerpt-only isolation and delayed provider result suppression; no general injection guarantee'),
 ('C06','Offline and outage recovery','Target device no-network, timeout, provider errors, and no fabricated current facts','research','48759589986','Local lookup and mock outage passed; physical network transitions untested'),
 ('C07','Budget and cache','Host-enforced per-user request limits, provider consent, TTL, retention and isolation; no owner billing','research','48759589986','Atomic session cap, cache invalidation, and late response tests; host quota enforcement untested'),
 ('C08','Deployment and secrets','Existing app provider selection, protected user credential, capability-aware transport and target device smoke; no owner key required','research','48759589986','Mock profile-bound provider contract passed; actual app integration and credential protection untested')]
def report():
    d=original();old=d['criteria']
    for c in old:
        if c['id'] in EVIDENCE:
            run,note=EVIDENCE[c['id']];c.update(state='research',research_run=run,evidence_note=note)
        c['accepted']=False
    # Preserve the old weighting within the legacy scope. New internet
    # scope uses counts only until product weights are agreed by owner.
    new=[dict(id=k,group='connect',weight=None,title=t,acceptance=g,state=s,research_run=r,evidence_note=n,accepted=False) for k,t,g,s,r,n in CONNECT]
    allc=old+new
    return dict(schema=2,legacy_criteria=40,connect_criteria=8,criteria_count=len(allc),legacy_weight_total=sum(c['weight'] for c in old),criteria=allc,counts={s:sum(c['state']==s for c in allc) for s in ('research','open','device','external')},accepted_count=sum(c['accepted'] for c in allc),release_eligible=False,scope='dated evidence snapshot; research evidence not acceptance; no combined maturity percentage or new weighting assumed')
class Tests(unittest.TestCase):
    def test_unique(self):
        d=report();self.assertEqual(d['criteria_count'],48);self.assertEqual(len({c['id'] for c in d['criteria']}),48)
        self.assertEqual(sum(d['counts'].values()),48)
    def test_no_false_pass(self):
        d=report();self.assertEqual(d['accepted_count'],0);self.assertFalse(d['release_eligible'])
    def test_legacy_preserved(self):
        d=report();self.assertEqual(d['legacy_weight_total'],100);self.assertTrue(all(c['weight'] is None for c in d['criteria'] if c['group']=='connect'))
    def test_evidence(self):
        d=report();self.assertTrue(all(c['research_run'] is None or c['research_run'].isdigit() for c in d['criteria']))
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));assert t.wasSuccessful()
    d=report();print(json.dumps(dict(experiment='qualitylab_acceptance_v2',criteria_count=d['criteria_count'],counts=d['counts'],accepted_count=d['accepted_count'],release_eligible=False,scope=d['scope'])),flush=True)
    print(json.dumps(d,indent=2))
