"""Team2 maturity acceptance registry, initial conservative evidence snapshot.
Not a release authority. Research results never imply physical device acceptance.
Every criterion starts unaccepted; only explicit independent evidence can change it.
"""
import json,unittest
GROUPS=[
("intelligence",15,[
("I01","Open conversation","Independent expert-scored multi-turn tutor benchmark","research","48644453358"),
("I02","Context understanding","Independent bilingual intent/context accuracy >=95%","research","48647743696"),
("I03","CEFR A1-C2 adaptation","Human teacher assessment across all six levels","research","48648555902"),
("I04","Unknown fact abstention","Independent missing/conflicting facts >=99% correct abstention","research","48648986449"),
("I05","Correct explanations and examples","Independent teacher acceptance >=95%","open",None)]),
("live",15,[
("L01","Full duplex","Real Android simultaneous capture/playback without self-trigger","device",None),
("L02","Barge-in","Physical playback stop P95 <=150ms; false interrupts <=2%","research","48648555902"),
("L03","First audible reply","Real device end-of-turn to audible reply P95 <=1000ms","research","48649669455"),
("L04","Echo/double talk","Physical room and headset tests; near speech preserved","research","48648555902"),
("L05","Turn taking","Independent learner pause/resume/endpoint evaluation","research","48643759244")]),
("speech",15,[
("S01","Learner ASR","Independent learner clean WER <=5%; accent strata","research","48637248365"),
("S02","Phone error detection","Independent expert phoneme labels; false diagnosis <=2%","research",None),
("S03","Stress and rhythm","Human-labelled held-out learner stress and rhythm evaluation","research",None),
("S04","Accent and noise","Independent learner noise/accent robustness cohorts","research","48637248365"),
("S05","False diagnosis control","Pre-registered sensitivity and false-positive criteria, no fabricated diagnosis","research",None)]),
("grammar",10,[
("G01","Sentence detection","Independent learner sentence quality gate","research","48562361223"),
("G02","Edit localization","Independent expert edit span precision/recall","research","48620640875"),
("G03","Correction","Independent precision >=95%, recall >=40%","research","48632809991"),
("G04","Explanations","Independent teacher approval for grammar explanations","open",None),
("G05","Valid text preservation","Independent valid false correction <=2%","research","48632809991")]),
("memory",10,[
("M01","Persistent consented memory","Opt-in, delete, export, data isolation and device tests","open",None),
("M02","Learner level tracking","Longitudinal teacher-validated level estimates","open",None),
("M03","Recurring errors","Verified error evidence, no ASR-derived false records","open",None),
("M04","Personalized learning plans","Teacher-validated plans and longitudinal efficacy","open",None),
("M05","Update/conflict handling","Independent paraphrase, conflict, missing-fact tests","research","48648986449")]),
("voice",5,[
("V01","Natural prosody","Blind listening study with multiple raters and fixed prompts","research","48648986449"),
("V02","Supportive voice styles","Blind listening and pedagogy review","research","48648986449"),
("V03","Response to vocal cues","Consent, uncertainty, independent validation, no emotion diagnosis","open",None),
("V04","US/UK accents","Independent pronunciation and accent review","research","48642235005"),
("V05","Continuous streaming speech","Real playback underrun and cancellation test","research","48644453358")]),
("performance",20,[
("P01","50-100 MiB core","Actual signed arm64 core APK <=100 MiB with capabilities verified","research","48634885550"),
("P02","Separate model packs","Android signed install, rollback resistance, runtime smoke test","research","48638889053"),
("P03","Memory and battery","Measured RAM, thermal and battery budgets on supported devices","device",None),
("P04","Phone and tablet","Supported device/ABI layout, audio routing and native runtime acceptance","device",None),
("P05","Long session stability","60 minute duplex stress test, no crash, no stale audio","device",None)]),
("release",10,[
("R01","Independent learner assessment","Consented, disjoint learner cohort and independent scoring","external",None),
("R02","Teacher review","Independent English teacher approval and error analysis","external",None),
("R03","Rights and security","Review every model/data redistribution right, keys and threat model","research","48638889053"),
("R04","End-to-end testing","Fixed commit, real devices, all engines, fallback and failure paths","research","48649669455"),
("R05","Release approval","Fixed accepted artifact, owner approval and production signing","external",None)])]
def report():
    criteria=[]
    for group,weight,rows in GROUPS:
        for key,title,gate,state,run in rows:
            criteria.append(dict(id=key,group=group,weight=weight/5,title=title,acceptance=gate,state=state,research_run=run,accepted=False))
    return dict(schema=1,policy="Strict release acceptance only; not comparable to earlier subjective maturity scores. Research results are progress, not accepted release points.",criteria=criteria,counts={state:sum(c["state"]==state for c in criteria) for state in ("research","open","device","external")},accepted_count=sum(c["accepted"] for c in criteria),total_weight=sum(c["weight"] for c in criteria),release_eligible=False)
class RegistryTests(unittest.TestCase):
    def test_40(self):self.assertEqual(len(report()["criteria"]),40)
    def test_weight(self):self.assertEqual(report()["total_weight"],100)
    def test_unique(self):
        ids=[c["id"] for c in report()["criteria"]];self.assertEqual(len(ids),len(set(ids)))
    def test_no_false_pass(self):
        self.assertFalse(report()["release_eligible"]);self.assertEqual(report()["accepted_count"],0)
    def test_acceptance_specified(self):
        self.assertTrue(all(len(c["acceptance"])>15 for c in report()["criteria"]))
if __name__=="__main__":
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RegistryTests))
    if not t.wasSuccessful():raise SystemExit(1)
    print(json.dumps(report(),indent=2))
