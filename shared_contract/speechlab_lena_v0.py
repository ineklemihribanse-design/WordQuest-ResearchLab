"""Research bridge v0.1. No network, audio storage or model release approval."""
from dataclasses import dataclass, field
import math,re
INVENTORY="arpabet39-unstressed-v1"
PHONES=frozenset("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split())
assert len(PHONES)==39
def integer(v):return type(v) is int and v>=0
def token(v):return isinstance(v,str) and bool(re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}",v))
def digest(v):return isinstance(v,str) and bool(re.fullmatch(r"[a-f0-9]{64}",v))
def confidence(v):return type(v) in (int,float) and math.isfinite(v) and 0<=v<=1
@dataclass(frozen=True)
class Policy:
    """Trusted local registry entry, never constructed from an incoming event."""
    calibration_version:str
    evidence_versions:tuple
    inventory_version:str=INVENTORY
    min_confidence:float=1.0
    independent_validated:bool=False
    release_approved:bool=False
@dataclass
class Stream:
    next_sequence:int=0
    next_sample:int=0
    broken:bool=False
    def frame(self,seq,start,count,pcm,dropped=0,discontinuity=False):
        good=(integer(seq) and integer(start) and type(count) is int and count in (160,320)
              and isinstance(pcm,bytes) and len(pcm)==2*count and type(dropped) is int and dropped==0
              and discontinuity is False and seq==self.next_sequence and start==self.next_sample)
        if not good:self.broken=True;return False
        self.next_sequence+=1;self.next_sample+=count
        return not self.broken
@dataclass
class Utterance:
    session_id:str
    utterance_id:str
    reference_id:str
    audio_route:str
    resample_version:str
    capture:Stream=field(default_factory=Stream)
    render:Stream=field(default_factory=Stream)
    seen:set=field(default_factory=set)
    ended:bool=False
    interrupted:bool=False
    quality:str="unknown"
    def ingest(self,stream,sequence,start_sample,sample_count,pcm,*,route,resample_version,dropped_samples=0,discontinuity=False):
        if self.ended or self.interrupted:return False
        if route!=self.audio_route or resample_version!=self.resample_version:
            self.interrupted=True;return False
        if stream not in ("capture","render"):return False
        return getattr(self,stream).frame(sequence,start_sample,sample_count,pcm,dropped_samples,discontinuity)
    def finalize(self,quality):
        self.ended=True
        self.quality=quality if quality in ("good","poor","unknown") else "unknown"
    def interrupt(self):self.interrupted=True
def result(action,reason,event_type="abstain"):
    return {"action":action,"reason":reason,"event_type":event_type}
def decide(u,event,registry=None):
    """Only trusted caller supplies registry; defaults to empty (all abstain)."""
    if not isinstance(event,dict):return result("abstain","malformed_event")
    if u.interrupted or any(event.get(k)!=getattr(u,k) for k in ("session_id","utterance_id","reference_id")):
        return result("discard","stale_or_interrupted")
    eid=event.get("event_id")
    if not token(eid):return result("abstain","invalid_event_id")
    if eid in u.seen:return result("discard","duplicate_event")
    if not u.ended:return result("abstain","utterance_not_final")
    u.seen.add(eid)
    if u.capture.broken or u.render.broken or u.capture.next_sample<=0:return result("abstain","audio_discontinuity")
    if u.quality!="good":return result("abstain","audio_quality_"+u.quality)
    if event.get("inventory_version")!=INVENTORY:return result("abstain","unknown_inventory")
    kind=event.get("event_type")
    if kind=="abstain":return result("abstain","upstream_abstained")
    if kind not in ("sub","del","ins","none"):return result("abstain","unknown_event_type")
    e,o=event.get("expected_phone"),event.get("observed_phone")
    if not ((e is None or isinstance(e,str) and e in PHONES) and (o is None or isinstance(o,str) and o in PHONES)):
        return result("abstain","unknown_phone")
    valid={"sub":e is not None and o is not None and e!=o,"del":e is not None and o is None,
           "ins":e is None and o is not None,"none":e is None and o is None}[kind]
    if not valid:return result("abstain","invalid_phone_shape")
    lo,hi=event.get("start_sample"),event.get("end_sample")
    if not(integer(lo) and integer(hi) and lo<=hi<=u.capture.next_sample and (kind=="del" or hi>lo)):
        return result("abstain","invalid_span")
    if event.get("decision_status")!="evaluated":return result("abstain","not_evaluated")
    cal=event.get("calibration_version");p=event.get("confidence");ev=event.get("evidence_versions")
    pid=event.get("policy_id")
    if not(token(cal) and token(pid) and confidence(p) and isinstance(ev,dict) and ev and all(token(k) and digest(v) for k,v in ev.items())):
        return result("abstain","invalid_evidence")
    policy=(registry or {}).get(pid)
    if not isinstance(policy,Policy) or not policy.independent_validated or not policy.release_approved:
        return result("abstain","policy_not_approved")
    if (policy.inventory_version!=INVENTORY or policy.calibration_version!=cal
        or policy.evidence_versions!=tuple(sorted(ev.items())) or not confidence(policy.min_confidence)
        or p<policy.min_confidence):
        return result("abstain","policy_mismatch_or_low_confidence")
    return result("no_correction" if kind=="none" else "correction_candidate","approved_evidence",kind)
