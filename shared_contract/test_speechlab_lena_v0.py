import unittest
from shared_contract.speechlab_lena_v0 import *
HASH="a"*64
class ContractTests(unittest.TestCase):
    def setUp(self):
        self.u=Utterance("s","u","ref","speaker","resample-v1")
        self.event=dict(session_id="s",utterance_id="u",reference_id="ref",event_id="e",event_type="sub",expected_phone="IY",observed_phone="IH",start_sample=0,end_sample=320,inventory_version=INVENTORY,decision_status="evaluated",confidence=.97,calibration_version="cal1",policy_id="fixture-only",evidence_versions={"fixture":HASH})
        # Synthetic fixture allowlist only; never imported by production.
        self.registry={"fixture-only":Policy("cal1",(("fixture",HASH),),min_confidence=.95,independent_validated=True,release_approved=True)}
    def feed(self,**kw):
        opts=dict(route="speaker",resample_version="resample-v1");opts.update(kw)
        return self.u.ingest("capture",0,0,320,bytes(640),**opts)
    def ready(self,quality="good"):
        self.assertTrue(self.feed());self.u.finalize(quality)
    def check(self,expected,action="abstain",registry=None,**changes):
        self.event.update(changes);r=decide(self.u,self.event,registry);self.assertEqual((r["action"],r["reason"]),(action,expected))
    def test_default_closed(self):
        self.ready();self.check("policy_not_approved")
    def test_forged_approval(self):
        self.ready();self.check("policy_not_approved",release_approved=True)
    def test_sub_fixture(self):
        self.ready();self.check("approved_evidence","correction_candidate",self.registry)
    def test_del_anchor(self):
        self.ready();self.check("approved_evidence","correction_candidate",self.registry,event_type="del",observed_phone=None,end_sample=0)
    def test_ins_fixture(self):
        self.ready();self.check("approved_evidence","correction_candidate",self.registry,event_type="ins",expected_phone=None)
    def test_none_requires_gate(self):
        self.ready();self.check("policy_not_approved",event_type="none",expected_phone=None,observed_phone=None)
    def test_none_fixture(self):
        self.ready();self.check("approved_evidence","no_correction",self.registry,event_type="none",expected_phone=None,observed_phone=None)
    def test_low_confidence(self):
        self.ready();self.check("policy_mismatch_or_low_confidence",registry=self.registry,confidence=.5)
    def test_nan(self):
        self.ready();self.check("invalid_evidence",registry=self.registry,confidence=float("nan"))
    def test_wrong_hash(self):
        self.ready();self.check("policy_mismatch_or_low_confidence",registry=self.registry,evidence_versions={"fixture":"b"*64})
    def test_wrong_cal(self):
        self.ready();self.check("policy_mismatch_or_low_confidence",registry=self.registry,calibration_version="old")
    def test_invalid_inventory(self):
        self.ready();self.check("unknown_inventory",inventory_version="ipa")
    def test_no_implicit_ipa(self):
        self.ready();self.check("unknown_phone",expected_phone="iː")
    def test_same_phone(self):
        self.ready();self.check("invalid_phone_shape",observed_phone="IY")
    def test_invalid_del(self):
        self.ready();self.check("invalid_phone_shape",event_type="del")
    def test_out_of_range(self):
        self.ready();self.check("invalid_span",end_sample=321)
    def test_stale(self):
        self.ready();self.check("stale_or_interrupted","discard",utterance_id="previous")
    def test_interrupt(self):
        self.ready();self.u.interrupt();self.check("stale_or_interrupted","discard")
    def test_duplicate(self):
        self.ready();self.check("policy_not_approved");self.check("duplicate_event","discard")
    def test_unknown_quality(self):
        self.ready("unknown");self.check("audio_quality_unknown")
    def test_poor_quality(self):
        self.ready("poor");self.check("audio_quality_poor")
    def test_gap(self):
        self.assertTrue(self.feed())
        self.assertFalse(self.u.ingest("capture",2,320,160,bytes(320),route="speaker",resample_version="resample-v1"))
        self.u.finalize("good");self.check("audio_discontinuity")
    def test_wrong_pcm_size(self):
        self.assertFalse(self.u.ingest("capture",0,0,320,bytes(639),route="speaker",resample_version="resample-v1"))
        self.u.finalize("good");self.check("audio_discontinuity")
    def test_route_change(self):
        self.assertFalse(self.feed(route="bluetooth"));self.check("stale_or_interrupted","discard")
    def test_drop(self):
        self.assertFalse(self.feed(dropped_samples=160));self.u.finalize("good");self.check("audio_discontinuity")
    def test_contiguous_frames(self):
        self.assertTrue(self.feed());self.assertTrue(self.u.ingest("capture",1,320,160,bytes(320),route="speaker",resample_version="resample-v1"))
        self.assertEqual(self.u.capture.next_sample,480)
    def test_render_clock_separate(self):
        self.assertTrue(self.feed());self.assertTrue(self.u.ingest("render",0,0,160,bytes(320),route="speaker",resample_version="resample-v1"))
        self.assertEqual((self.u.capture.next_sample,self.u.render.next_sample),(320,160))
    def test_not_final(self):
        self.assertTrue(self.feed());self.check("utterance_not_final")
    def test_upstream_abstain(self):
        self.ready();self.check("upstream_abstained",event_type="abstain")
    def test_not_evaluated(self):
        self.ready();self.check("not_evaluated",decision_status="pending")
if __name__=="__main__":unittest.main()
