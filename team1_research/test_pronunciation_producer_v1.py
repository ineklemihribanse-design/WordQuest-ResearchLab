"""Cross-team producer-to-consumer regressions; synthetic fixtures only."""
import unittest
from team1_research.pronunciation_producer_v1 import produce
from team2_research.pronunciation_bridge_v1 import PronunciationBridge
class Integration(unittest.TestCase):
    def setUp(self):
        self.b=PronunciationBridge()
        self.uid=self.b.begin("ref","speaker","resample-v1")
    def frame(self,seq=0,start=0,**kwargs):
        kw=dict(route="speaker",resample_version="resample-v1");kw.update(kwargs)
        return self.b.frame(self.uid,"capture",seq,start,320,bytes(640),**kw)
    def event(self,**kwargs):
        kw=dict(session_id=self.b.session_id,utterance_id=self.uid,reference_id="ref",event_id="e",start_sample=0,end_sample=320,capture_samples=320,quality="good",kind="sub",expected="IY",observed="IH")
        kw.update(kwargs);return produce(**kw)
    def finish(self,q="good"):
        self.assertTrue(self.frame());self.assertTrue(self.b.finalize(self.uid,quality=q))
    def test_no_model_claim(self):
        self.finish();e=self.event()
        self.assertEqual(e["event_type"],"abstain");self.assertIsNone(e["confidence"]);self.assertIsNone(e["observed_phone"])
        self.assertEqual(self.b.feedback(e)["action"],"abstain")
    def test_del(self):
        self.finish();e=self.event(kind="del",observed=None,end_sample=0)
        self.assertEqual(e["reason"],"research_policy_not_approved");self.assertEqual(self.b.feedback(e)["action"],"abstain")
    def test_ins(self):
        self.finish();e=self.event(kind="ins",expected=None)
        self.assertEqual(e["reason"],"research_policy_not_approved");self.assertEqual(self.b.feedback(e)["action"],"abstain")
    def test_unknown_quality(self):
        self.finish("unknown");e=self.event(quality="unknown")
        self.assertEqual(e["reason"],"audio_quality_uncertain");self.assertIn("microphone",self.b.feedback(e)["reply"])
    def test_unmapped_phone(self):
        self.finish();e=self.event(expected="iː")
        self.assertEqual(e["reason"],"unmapped_or_invalid_phone");self.assertEqual(self.b.feedback(e)["action"],"abstain")
    def test_invalid_span(self):
        self.finish();e=self.event(end_sample=321);self.assertEqual(e["reason"],"invalid_span")
    def test_stale(self):
        self.finish();e=self.event();self.b.begin("ref","speaker","resample-v1")
        self.assertEqual(self.b.feedback(e)["action"],"discard")
    def test_gap(self):
        self.frame();self.assertFalse(self.frame(2,320));self.b.finalize(self.uid,quality="good")
        self.assertEqual(self.b.feedback(self.event())["reason"],"audio_discontinuity")
    def test_interruption(self):
        self.finish();self.b.interrupt();self.assertIsNone(self.b.feedback(self.event())["reply"])
    def test_duplicate(self):
        self.finish();e=self.event();self.b.feedback(e);self.assertEqual(self.b.feedback(e)["reason"],"duplicate_event")
    def test_route(self):
        self.assertFalse(self.frame(route="bluetooth"));self.assertEqual(self.b.feedback(self.event())["action"],"discard")
    def test_none_not_approved(self):
        self.finish();self.assertEqual(self.b.feedback(self.event(kind="none",expected=None,observed=None))["action"],"abstain")
if __name__=="__main__":unittest.main()
