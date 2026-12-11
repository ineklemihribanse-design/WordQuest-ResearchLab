"""Team2 adapter for shared SpeechLab/Lena research contract v0.1.
No approval registry, raw PCM retention, arbitrary correction, or APK changes."""
import json,threading,unittest,uuid
from shared_contract.speechlab_lena_v0 import Utterance,decide,token,INVENTORY

class PronunciationBridge:
    def __init__(self):
        self.lock=threading.RLock();self.session_id=uuid.uuid4().hex
        self.active=None
    def begin(self,reference_id,route,resample_version):
        if not all(token(x) for x in (reference_id,route,resample_version)):raise ValueError('invalid metadata')
        with self.lock:
            if self.active:self.active.interrupt()
            self.active=Utterance(self.session_id,uuid.uuid4().hex,reference_id,route,resample_version)
            return self.active.utterance_id
    def frame(self,utterance_id,stream,sequence,start_sample,sample_count,pcm,**kw):
        with self.lock:
            u=self.active
            if u is None or u.utterance_id!=utterance_id:return False
            return u.ingest(stream,sequence,start_sample,sample_count,pcm,**kw)
    def finalize(self,utterance_id,*,quality):
        with self.lock:
            u=self.active
            if u is None or u.utterance_id!=utterance_id or u.ended or u.interrupted:return False
            u.finalize(quality);return True
    def interrupt(self):
        with self.lock:
            if self.active:self.active.interrupt()
    def close(self):
        with self.lock:
            self.interrupt();self.active=None;self.session_id=uuid.uuid4().hex
    def feedback(self,event):
        # Deliberately no externally supplied policy registry. The research
        # adapter cannot promote any event to an approved correction.
        with self.lock:
            if self.active is None:return dict(action='discard',reason='no_active_utterance',reply=None)
            result=decide(self.active,event)
            if result['action']=='discard':return dict(**result,reply=None)
            reason=result['reason']
            if reason in ('audio_quality_unknown','audio_quality_poor','audio_discontinuity'):
                reply='I could not assess the sound reliably. Could you check your microphone and try again?'
            else:reply='Would you like to listen to the example and try again?'
            # No event type/phone/confidence transmitted to general model,
            # grammar, memory, or learner-level scoring.
            return dict(action='abstain',reason=reason,reply=reply)

class Tests(unittest.TestCase):
    def setUp(self):
        self.b=PronunciationBridge();self.u=self.b.begin('exercise1','speaker','resample-v1')
        self.e=dict(session_id=self.b.session_id,utterance_id=self.u,reference_id='exercise1',event_id='event1',event_type='sub',expected_phone='IY',observed_phone='IH',start_sample=0,end_sample=320,inventory_version=INVENTORY,decision_status='evaluated',confidence=.99,calibration_version='cal1',policy_id='forged',evidence_versions={'model':'a'*64},release_approved=True)
    def feed(self,seq=0,start=0,**kw):
        v=dict(route='speaker',resample_version='resample-v1');v.update(kw)
        return self.b.frame(self.u,'capture',seq,start,320,bytes(640),**v)
    def ready(self,quality='good'):
        self.assertTrue(self.feed());self.assertTrue(self.b.finalize(self.u,quality=quality))
    def test_no_correction(self):
        self.ready();r=self.b.feedback(self.e)
        self.assertEqual(r['reason'],'policy_not_approved');self.assertEqual(r['action'],'abstain')
        self.assertNotIn('IH',r['reply'])
    def test_unknown_quality(self):
        self.ready('unknown');self.assertIn('microphone',self.b.feedback(self.e)['reply'])
    def test_gap(self):
        self.feed();self.assertFalse(self.feed(2,320));self.b.finalize(self.u,quality='good')
        self.assertEqual(self.b.feedback(self.e)['reason'],'audio_discontinuity')
    def test_stale(self):
        self.ready();self.b.begin('exercise2','speaker','resample-v1');self.assertEqual(self.b.feedback(self.e)['action'],'discard');self.assertFalse(self.feed())
    def test_interrupted(self):
        self.ready();self.b.interrupt();self.assertIsNone(self.b.feedback(self.e)['reply'])
    def test_duplicate(self):
        self.ready();self.b.feedback(self.e);self.assertEqual(self.b.feedback(self.e)['reason'],'duplicate_event')
    def test_no_finalize_rewrite(self):
        self.ready('poor');self.assertFalse(self.b.finalize(self.u,quality='good'));self.assertEqual(self.b.feedback(self.e)['reason'],'audio_quality_poor')
    def test_route(self):
        self.assertFalse(self.feed(route='bluetooth'));self.assertFalse(self.b.finalize(self.u,quality='good'));self.assertEqual(self.b.feedback(self.e)['action'],'discard')
    def test_close(self):
        self.ready();self.b.close();self.assertEqual(self.b.feedback(self.e)['action'],'discard')
    def test_no_none_claim(self):
        self.ready();self.e.update(event_type='none',expected_phone=None,observed_phone=None)
        self.assertEqual(self.b.feedback(self.e)['action'],'abstain')
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='team2_pronunciation_bridge_v1',tests=t.testsRun,passed=t.wasSuccessful(),release_eligible=False,scope='shared contract adapter; synthetic data; empty approval registry; no automatic correction or actual audio/Android')),flush=True)
    raise SystemExit(not t.wasSuccessful())
