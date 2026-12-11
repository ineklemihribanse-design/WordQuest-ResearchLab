"""Offline validation for proposed physical-device clock/route evidence.
No Android integration; synthetic fixtures are never physical measurements.
No PCM, user identifiers or approved quality policies."""
import math,statistics,unittest,json
from dataclasses import dataclass
@dataclass(frozen=True)
class Anchor:
    native_frame:int
    monotonic_ns:int
    uncertainty_ns:int
@dataclass(frozen=True)
class Stream:
    epoch:str
    clock_id:str
    rate:int
    route:str
    anchors:tuple
    dropped_frames:int=0
    discontinuity:bool=False
def integer(v):return type(v) is int and v>=0
def inspect(s):
    if not isinstance(s,Stream) or not all(isinstance(x,str) and x for x in (s.epoch,s.clock_id,s.route)):return None
    if s.rate not in (16000,48000) or not integer(s.dropped_frames) or s.dropped_frames or s.discontinuity is not False:return None
    if len(s.anchors)<3:return None
    if any(not isinstance(a,Anchor) or not all(integer(v) for v in (a.native_frame,a.monotonic_ns,a.uncertainty_ns)) for a in s.anchors):return None
    a=s.anchors
    if any(y.native_frame<=x.native_frame or y.monotonic_ns<=x.monotonic_ns for x,y in zip(a,a[1:])):return None
    elapsed=a[-1].monotonic_ns-a[0].monotonic_ns
    if elapsed<1000000000:return None
    # Relative coordinates avoid cancellation at large monotonic timestamps.
    n=a[-1].native_frame-a[0].native_frame;ns_per_frame=elapsed/n
    ppm=(1e9/ns_per_frame/s.rate-1)*1e6
    residual=max(abs((v.monotonic_ns-a[0].monotonic_ns)-(v.native_frame-a[0].native_frame)*ns_per_frame) for v in a)
    # Descriptive uncertainty budget, not a statistically calibrated bound.
    u=max(v.uncertainty_ns for v in a)+residual
    return dict(drift_ppm=ppm,anchor_residual_ns=residual,uncertainty_ns=u,elapsed_ns=elapsed)
def pair(c,r,*,hardware_clock_verified=False,loopback=None):
    def reject(reason):return dict(status="unknown",reason=reason,alignment_error_samples=None)
    cc,rr=inspect(c),inspect(r)
    if cc is None or rr is None:return reject("invalid_or_discontinuous_anchors")
    if c.epoch!=r.epoch or c.route!=r.route or c.clock_id!=r.clock_id:return reject("epoch_route_clock_mismatch")
    if hardware_clock_verified is not True:return reject("hardware_clock_not_verified")
    # Independent physical loopback measurement: equal IDs never prove alignment.
    # Each tuple is (measured lag in 16k samples, estimated uncertainty in samples).
    # Caller must supply actual measurement provenance in a physical test report.
    if not isinstance(loopback,(tuple,list)) or len(loopback)<3:return reject("loopback_missing")
    if any(not isinstance(p,(tuple,list)) or len(p)!=2 or not all(integer(z) for z in p) for p in loopback):return reject("loopback_invalid")
    lag=[p[0] for p in loopback];unc=[p[1] for p in loopback]
    center=statistics.median(lag)
    budget=math.ceil(max(abs(v-center)+u for v,u in loopback)+(cc["uncertainty_ns"]+rr["uncertainty_ns"])*16000/1e9)
    return dict(status="descriptive_only",reason="candidate_physical_measurement_requires_provenance",lag_median_samples=center,alignment_error_samples=None,observed_lag_uncertainty_samples=budget,capture=cc,render=rr)
class Tests(unittest.TestCase):
    def setUp(self):
        self.c=Stream("e","m",48000,"speaker",(Anchor(0,10**15,1000),Anchor(48000,10**15+10**9,1000),Anchor(96000,10**15+2*10**9,1000)))
        self.r=Stream("e","m",16000,"speaker",(Anchor(0,10**15,1000),Anchor(16000,10**15+10**9,1000),Anchor(32000,10**15+2*10**9,1000)))
    def test_rate(self):self.assertAlmostEqual(inspect(self.c)["drift_ppm"],0.)
    def test_no_hardware_proof(self):self.assertEqual(pair(self.c,self.r)["reason"],"hardware_clock_not_verified")
    def test_no_loopback(self):self.assertEqual(pair(self.c,self.r,hardware_clock_verified=True)["reason"],"loopback_missing")
    def test_descriptive_not_approval(self):
        d=pair(self.c,self.r,hardware_clock_verified=True,loopback=[(320,2),(322,2),(318,2)])
        self.assertEqual(d["status"],"descriptive_only");self.assertIsNone(d["alignment_error_samples"]);self.assertEqual(d["lag_median_samples"],320)
    def test_route(self):
        from dataclasses import replace
        self.assertEqual(pair(self.c,replace(self.r,route="bt"))["reason"],"epoch_route_clock_mismatch")
    def test_epoch(self):
        from dataclasses import replace
        self.assertEqual(pair(self.c,replace(self.r,epoch="other"))["reason"],"epoch_route_clock_mismatch")
    def test_drop(self):
        from dataclasses import replace
        self.assertIsNone(inspect(replace(self.c,dropped_frames=1)))
    def test_discontinuity(self):
        from dataclasses import replace
        self.assertIsNone(inspect(replace(self.c,discontinuity=True)))
    def test_reorder(self):
        from dataclasses import replace
        self.assertIsNone(inspect(replace(self.c,anchors=self.c.anchors[::-1])))
    def test_bad_anchor(self):
        from dataclasses import replace
        self.assertIsNone(inspect(replace(self.c,anchors=(Anchor(0,0,-1),*self.c.anchors[1:]))))
    def test_short(self):
        from dataclasses import replace
        self.assertIsNone(inspect(replace(self.c,anchors=self.c.anchors[:2])))
    def test_invalid_loopback(self):self.assertEqual(pair(self.c,self.r,hardware_clock_verified=True,loopback=[(320,2),(322,-2),(318,2)])["reason"],"loopback_invalid")
if __name__=="__main__":
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment="device_clock_measurement_v1",tests=r.testsRun,passed=r.wasSuccessful(),scope="synthetic offline timestamp and loopback evidence validator, no actual device measurements",release_approved=False)),flush=True)
    raise SystemExit(not r.wasSuccessful())
