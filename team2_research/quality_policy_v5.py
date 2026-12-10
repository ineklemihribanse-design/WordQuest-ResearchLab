"""Reliability policy research fixtures. Pure Python, no production integration.
No teacher correction without independent evidence and matching immutable scope.
Learning claims from reliable delayed recall, not from uncertain ASR alone.
"""
from dataclasses import dataclass
from enum import Enum
import random,unittest
class Action(str,Enum):
    HOLD='hold'
    CLARIFY='clarify'
    NEUTRAL='neutral'
    CORRECT='correct'
@dataclass(frozen=True)
class Scope:
    session:str
    turn:int
    generation:int
@dataclass(frozen=True)
class Evidence:
    scope:Scope
    transcript_final:bool
    audio_valid:bool
    active_speech:bool
    model_agreement:bool
    correction_gate_pass:bool
    independent_verified_span:bool
    raw_observed:str
    start:int
    end:int
    original:str
    replacement:str
def decide(current,e):
    if current!=e.scope or e.active_speech:return Action.HOLD
    if not e.transcript_final:return Action.HOLD
    if not e.audio_valid or not e.model_agreement:return Action.CLARIFY
    if not e.correction_gate_pass or not e.independent_verified_span:return Action.NEUTRAL
    if not (0<=e.start<e.end<=len(e.raw_observed)) or e.raw_observed[e.start:e.end]!=e.original:return Action.NEUTRAL
    if not e.replacement.strip() or e.original==e.replacement:return Action.NEUTRAL
    return Action.CORRECT
@dataclass(frozen=True)
class Review:
    scope:Scope
    event_id:str
    item_id:str
    outcome:bool
    source:str
    independently_verified:bool
    delayed_seconds:int
class Ledger:
    def __init__(self):self.seen=set();self.events={}
    def record(self,current,e):
        if current!=e.scope or not e.independently_verified or e.source not in ('recognition','recall','production','speech_verified'):return False
        if not e.event_id or not e.item_id or e.delayed_seconds<0 or e.event_id in self.seen:return False
        self.seen.add(e.event_id);self.events.setdefault(e.item_id,[]).append(e);return True
    def mastery(self,item_id):
        # Research fixture: at least two verified delayed, unassisted successes;
        # recognition alone cannot establish production mastery.
        evidence=self.events.get(item_id,[])
        good=[e for e in evidence if e.outcome and e.source in ('recall','production','speech_verified') and e.delayed_seconds>=86400]
        return len({(e.scope.session,e.scope.turn) for e in good})>=2
def randomized():
    rng=random.Random(762);scope=Scope('fixture',5,10)
    valid=0;rejected=0
    for i in range(10000):
        wrong_scope=bool(rng.getrandbits(1));flags=[bool(rng.getrandbits(1)) for _ in range(6)]
        observed='He go home.';orig='go' if rng.getrandbits(1) else 'went';start=3 if rng.getrandbits(1) else -1
        e=Evidence(Scope('old',5,10) if wrong_scope else scope,*flags,observed,start,5,orig,'goes')
        decision=decide(scope,e)
        expected=not wrong_scope and flags[0] and flags[1] and not flags[2] and flags[3] and flags[4] and flags[5] and orig=='go' and start==3
        assert (decision==Action.CORRECT)==expected
        if expected:valid+=1
        else:rejected+=1
    print(__import__('json').dumps(dict(experiment='reliability_policy_randomized',cases=10000,eligible_correction_fixture=valid,blocked=rejected,scope='pure policy fixture, correction remains disabled in product',release_eligible=False)))
class Test(unittest.TestCase):
    def test_ledger(self):
        l=Ledger();s=Scope('a',1,1);t=Scope('b',1,1)
        self.assertFalse(l.record(s,Review(s,'x','item',True,'asr_uncertain',False,90000)))
        self.assertFalse(l.record(s,Review(t,'y','item',True,'recall',True,90000)))
        self.assertTrue(l.record(s,Review(s,'a','item',True,'recognition',True,90000)))
        self.assertFalse(l.mastery('item'))
        self.assertTrue(l.record(s,Review(s,'b','item',True,'recall',True,90000)))
        self.assertFalse(l.record(s,Review(s,'b','item',True,'recall',True,90000)))
        self.assertFalse(l.mastery('item'))
        self.assertTrue(l.record(t,Review(t,'c','item',True,'production',True,90000)))
        self.assertTrue(l.mastery('item'))
    def test_active_and_conflict(self):
        s=Scope('a',1,1)
        self.assertEqual(decide(s,Evidence(s,True,True,True,True,True,True,'He go.',3,5,'go','goes')),Action.HOLD)
        self.assertEqual(decide(s,Evidence(s,True,True,False,False,True,True,'He go.',3,5,'go','goes')),Action.CLARIFY)
if __name__=='__main__':
    randomized()
    unittest.main()
