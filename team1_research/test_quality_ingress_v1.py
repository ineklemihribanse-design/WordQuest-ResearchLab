"""Synthetic reference fixtures. Approved policy exists ONLY inside tests."""
import unittest
from team1_research.quality_ingress_v1 import QualityContext,QualityPolicy,inspect_quality
from team1_research.pronunciation_producer_v1 import produce
from team2_research.pronunciation_bridge_v1 import PronunciationBridge
class QualityIngressTests(unittest.TestCase):
    def setUp(self):
        self.bridge=PronunciationBridge();uid=self.bridge.begin("ref","speaker","r1")
        self.ctx=QualityContext(self.bridge.session_id,uid,"speaker","r1","clock1",320,True)
        self.e=dict(session_id=self.ctx.session_id,utterance_id=uid,route="speaker",resample_version="r1",clock_id="clock1",sample_rate=16000,channels=1,encoding="pcm16le",start_sample=0,end_sample=320,render_active=True,discontinuity=False,dropped_samples=0,clip_fraction=.001,snr_db=20.,vad_status="speech_present",echo_status="clear",double_talk="clear",aec_status="aligned",alignment_error_samples=16,render_clock_id="clock1",quality_policy_id="fixture",producer_sha256="a"*64)
        self.reg={"fixture":QualityPolicy("a"*64,12.,.01,32,True)}
    def check(self,expected,quality="unknown",**kw):
        e=dict(self.e,**kw);r=inspect_quality(self.ctx,e,self.reg)
        self.assertEqual(r,dict(quality=quality,reason=expected))
    def test_default_closed(self):
        self.assertEqual(inspect_quality(self.ctx,self.e)["reason"],"quality_policy_unvalidated")
    def test_fixture(self):self.check("trusted_quality_policy","good")
    def test_missing(self):self.assertEqual(inspect_quality(self.ctx,None)["reason"],"missing_evidence")
    def test_old_session(self):self.check("identity_or_clock_mismatch",session_id="old")
    def test_old_utterance(self):self.check("identity_or_clock_mismatch",utterance_id="old")
    def test_clock(self):self.check("identity_or_clock_mismatch",clock_id="other")
    def test_route(self):self.check("identity_or_clock_mismatch",route="bt")
    def test_rate(self):self.check("format_mismatch",sample_rate=48000)
    def test_coverage(self):self.check("incomplete_capture_coverage",end_sample=319)
    def test_render(self):self.check("render_state_mismatch",render_active=False)
    def test_drop(self):self.check("audio_discontinuity","poor",dropped_samples=1)
    def test_discontinuity(self):self.check("audio_discontinuity","poor",discontinuity=True)
    def test_nan(self):self.check("invalid_quality_metrics",snr_db=float("nan"))
    def test_clip(self):self.check("quality_threshold","poor",clip_fraction=.1)
    def test_noise(self):self.check("quality_threshold","poor",snr_db=5.)
    def test_vad(self):self.check("speech_not_established",vad_status="unknown")
    def test_echo(self):self.check("echo_or_double_talk_uncertain",echo_status="present")
    def test_doubletalk(self):self.check("echo_or_double_talk_uncertain",double_talk="unknown")
    def test_alignment(self):self.check("aec_alignment_unknown",aec_status="unknown")
    def test_render_clock(self):self.check("aec_alignment_unknown",render_clock_id="other")
    def test_alignment_limit(self):self.check("alignment_outside_policy",alignment_error_samples=33)
    def test_provenance(self):self.check("quality_policy_unvalidated",producer_sha256="b"*64)
    def test_forged(self):
        r=inspect_quality(self.ctx,dict(self.e,independently_validated=True));self.assertEqual(r["quality"],"unknown")
    def test_chain(self):
        b=self.bridge;c=self.ctx;uid=c.utterance_id
        self.assertTrue(b.frame(uid,"capture",0,0,320,bytes(640),route=c.route,resample_version=c.resample_version))
        q=inspect_quality(c,self.e)["quality"]
        self.assertTrue(b.finalize(uid,quality=q))
        e=produce(session_id=c.session_id,utterance_id=uid,reference_id="ref",event_id="e",start_sample=0,end_sample=320,capture_samples=320,quality=q,kind="sub",expected="IY",observed="IH")
        r=b.feedback(e);self.assertEqual(r["action"],"abstain");self.assertIn("microphone",r["reply"])
if __name__=="__main__":unittest.main()
