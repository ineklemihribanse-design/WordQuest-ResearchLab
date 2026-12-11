"""Team2 capture/render evidence adapter for research. No physical timestamps
are synthesized and no quality policy is approved. Host timestamps are inputs,
not proof of real hardware measurement. No raw PCM retained or logged."""
import hashlib,json,struct,threading,unittest,uuid
from dataclasses import dataclass
from shared_contract.speechlab_lena_v0 import integer,token,INVENTORY
from team1_research.quality_ingress_v1 import QualityContext,inspect_quality
from team2_research.pronunciation_bridge_v1 import PronunciationBridge

@dataclass(frozen=True)
class Anchor:
    frame:int
    ns:int
    rate:int
    uncertainty_ns:int

class Clock:
    def __init__(self):
        self.first=None;self.last=None;self.invalid=False
    def add(self,a):
        if self.invalid:return False
        if not isinstance(a,Anchor) or not all(integer(v) for v in (a.frame,a.ns,a.uncertainty_ns)) or type(a.rate) is not int or a.rate not in (16000,48000):
            self.invalid=True;return False
        if self.last and (a.rate!=self.last.rate or a.frame<=self.last.frame or a.ns<=self.last.ns):
            self.invalid=True;return False
        if self.first is None:self.first=a
        self.last=a;return True
    def summary(self):
        if self.invalid or self.first is None or self.first is self.last:return None
        a,b=self.first,self.last
        span=b.ns-a.ns;frames=b.frame-a.frame
        if span<=a.uncertainty_ns+b.uncertainty_ns:return None
        return dict(native_rate=a.rate,span_ns=span,frames=frames,
                    drift_ppm=round((frames*1e9/(span*a.rate)-1)*1e6,3),
                    endpoint_uncertainty_ns=a.uncertainty_ns+b.uncertainty_ns)

class CaptureEvidence:
    def __init__(self):
        self.lock=threading.RLock();self.bridge=PronunciationBridge();self.active=None
    def begin(self,reference,route,resample,*,clock_id):
        if not token(clock_id):raise ValueError('clock identity')
        with self.lock:
            u=self.bridge.begin(reference,route,resample)
            self.active=dict(u=u,route=route,resample=resample,clock=clock_id,
                 capture=Clock(),render=Clock(),samples=0,clipped=0,dropped=0,
                 broken=False,render_active=False,ended=False)
            return u
    def anchor(self,u,stream,anchor,*,clock_id):
        with self.lock:
            a=self.active
            if not a or a['u']!=u or a['ended'] or stream not in ('capture','render'):return False
            if clock_id!=a['clock'] or not a[stream].add(anchor):
                a['broken']=True;self.bridge.interrupt();return False
            return True
    def frame(self,u,stream,seq,start,count,pcm,*,route,resample,clock_id,dropped=0,discontinuity=False):
        with self.lock:
            a=self.active
            if not a or a['u']!=u or a['ended']:return False
            if stream not in ('capture','render') or clock_id!=a['clock']:
                a['broken']=True;self.bridge.interrupt();return False
            ok=self.bridge.frame(u,stream,seq,start,count,pcm,route=route,
                  resample_version=resample,dropped_samples=dropped,discontinuity=discontinuity)
            if not ok:
                a['broken']=True
                if integer(dropped):a['dropped']+=dropped
                return False
            if stream=='render':a['render_active']=True
            else:
                a['samples']+=count
                a['clipped']+=sum(abs(v[0])>=32767 for v in struct.iter_unpack('<h',pcm))
            return True
    def finish(self,u):
        with self.lock:
            a=self.active
            if not a or a['u']!=u or a['ended']:return None
            a['ended']=True
            c=QualityContext(self.bridge.session_id,u,a['route'],a['resample'],a['clock'],a['samples'],a['render_active'])
            # No verified VAD, SNR, echo or alignment source yet; unknown is
            # explicit even if capture/render counters appear synchronized.
            e=dict(session_id=c.session_id,utterance_id=u,route=c.route,resample_version=c.resample_version,
               clock_id=c.clock_id,sample_rate=16000,channels=1,encoding='pcm16le',start_sample=0,end_sample=c.capture_samples,
               render_active=c.render_active,discontinuity=a['broken'],dropped_samples=a['dropped'],
               clip_fraction=a['clipped']/a['samples'] if a['samples'] else None,
               snr_db=None,vad_status='unknown',echo_status='unknown',double_talk='unknown',
               aec_status='unknown',alignment_error_samples=None,render_clock_id=None,
               quality_policy_id='unvalidated',producer_sha256=hashlib.sha256(b'team2-capture-evidence-v1').hexdigest())
            result=inspect_quality(c,e)
            if a['broken']:result=dict(quality='poor',reason='audio_discontinuity')
            finalized=self.bridge.finalize(u,quality=result['quality'])
            return dict(evidence=e,quality=result,finalized=finalized,
                        capture_clock=a['capture'].summary(),render_clock=a['render'].summary())
    def feedback(self,event):
        with self.lock:return self.bridge.feedback(event)
    def interrupt(self):
        with self.lock:
            self.bridge.interrupt()
            if self.active:self.active['ended']=True

class Tests(unittest.TestCase):
    def setUp(self):
        self.x=CaptureEvidence();self.u=self.x.begin('ref','speaker','rs1',clock_id='mono1')
    def feed(self,stream='capture',seq=0,start=0,pcm=bytes(320),**kw):
        opts=dict(route='speaker',resample='rs1',clock_id='mono1');opts.update(kw)
        return self.x.frame(self.u,stream,seq,start,160,pcm,**opts)
    def test_unknown_without_anchors(self):
        self.assertTrue(self.feed());v=self.x.finish(self.u)
        self.assertEqual(v['quality']['quality'],'unknown');self.assertIsNone(v['capture_clock'])
        self.assertIsNone(v['evidence']['alignment_error_samples']);self.assertIsNone(v['evidence']['snr_db'])
    def test_clipping(self):
        self.feed(pcm=struct.pack('<160h',32767,-32768,*([0]*158)))
        self.assertAlmostEqual(self.x.finish(self.u)['evidence']['clip_fraction'],2/160)
    def test_clock_observations_not_alignment(self):
        for stream in ('capture','render'):
            self.assertTrue(self.x.anchor(self.u,stream,Anchor(0,1000000000,48000,1000),clock_id='mono1'))
            self.assertTrue(self.x.anchor(self.u,stream,Anchor(48000,2000000000,48000,1000),clock_id='mono1'))
            self.assertTrue(self.feed(stream))
        v=self.x.finish(self.u)
        self.assertEqual(v['capture_clock']['drift_ppm'],0);self.assertTrue(v['evidence']['render_active'])
        self.assertIsNone(v['evidence']['alignment_error_samples']);self.assertEqual(v['quality']['quality'],'unknown')
    def test_clock_drift(self):
        c=Clock();c.add(Anchor(0,0,16000,0));c.add(Anchor(16001,1000000000,16000,0))
        self.assertAlmostEqual(c.summary()['drift_ppm'],62.5)
    def test_clock_uncertainty(self):
        c=Clock();c.add(Anchor(0,0,16000,100));c.add(Anchor(1,100,16000,100))
        self.assertIsNone(c.summary())
    def test_clock_reset(self):
        self.x.anchor(self.u,'capture',Anchor(100,1000,48000,0),clock_id='mono1')
        self.assertFalse(self.x.anchor(self.u,'capture',Anchor(0,2000,48000,0),clock_id='mono1'))
        self.assertFalse(self.feed())
        self.assertFalse(self.x.finish(self.u)['finalized'])
    def test_wrong_clock(self):
        self.assertFalse(self.feed(clock_id='other'));self.assertFalse(self.x.finish(self.u)['finalized'])
    def test_gap(self):
        self.feed();self.assertFalse(self.feed(seq=2,start=160))
        self.assertEqual(self.x.finish(self.u)['quality']['quality'],'poor')
    def test_drop(self):
        self.assertFalse(self.feed(dropped=160));self.assertEqual(self.x.finish(self.u)['evidence']['dropped_samples'],160)
    def test_route(self):
        self.assertFalse(self.feed(route='bluetooth'));self.assertFalse(self.x.finish(self.u)['finalized'])
    def test_stale(self):
        old=self.u;self.u=self.x.begin('ref','speaker','rs1',clock_id='mono2')
        self.assertFalse(self.x.frame(old,'capture',0,0,160,bytes(320),route='speaker',resample='rs1',clock_id='mono1'))
        self.assertIsNone(self.x.finish(old))
    def test_finalize_once(self):
        self.feed();self.assertTrue(self.x.finish(self.u)['finalized']);self.assertIsNone(self.x.finish(self.u));self.assertFalse(self.feed())
    def test_unapproved_feedback(self):
        self.feed();self.x.finish(self.u)
        e=dict(session_id=self.x.bridge.session_id,utterance_id=self.u,reference_id='ref',event_id='e',event_type='sub',
               expected_phone='IY',observed_phone='IH',start_sample=0,end_sample=160,inventory_version=INVENTORY)
        self.assertEqual(self.x.feedback(e)['action'],'abstain');self.assertEqual(self.x.feedback(e)['action'],'discard')
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='team2_capture_evidence_v1',tests=t.testsRun,passed=t.wasSuccessful(),release_eligible=False,scope='synthetic timestamp/PCM contract; actual hardware time, alignment, SNR, and validated policy unavailable')),flush=True)
    raise SystemExit(not t.wasSuccessful())
