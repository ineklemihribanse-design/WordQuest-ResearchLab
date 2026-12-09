"""Team2 research-only live dialogue safety state machine. No app integration.
All tests are deterministic/fuzzed engineering fixtures, not live device evidence.
"""
from dataclasses import dataclass
import random,unittest,json,time
@dataclass(frozen=True)
class Key:
    session:int
    turn:int
    generation:int
class Session:
    def __init__(self):
        self.session=0;self.turn=0;self.generation=0;self.phase='CLOSED';self.seq=0
        self.pending=None;self.transcript=None;self.approved=set();self.events=set()
    @property
    def key(self):return Key(self.session,self.turn,self.generation)
    def invalidate(self):
        self.generation+=1;self.seq=0;self.pending=None;self.transcript=None;self.approved.clear()
    def open(self,sid):
        if sid<=self.session:return False
        self.invalidate();self.session=sid;self.turn=0;self.phase='WAIT';return True
    def speech(self,session,confirmed,echo_unknown):
        if session!=self.session or self.phase=='CLOSED' or not confirmed or echo_unknown:return None
        self.invalidate();self.turn+=1;self.phase='LISTEN';return self.key
    def resume(self,key):
        if key!=self.key or self.phase not in ('LISTEN','PAUSE','THINK'):return None
        self.invalidate();self.phase='LISTEN';return self.key
    def pause(self,key):
        if key!=self.key or self.phase!='LISTEN':return False
        self.phase='PAUSE';return True
    def complete(self,key,confirmed):
        if key!=self.key or self.phase!='PAUSE' or confirmed is not True:return False
        self.phase='THINK';return True
    def accept_transcript(self,key,text,final,verified):
        if key!=self.key or self.phase!='THINK' or final is not True or verified is not True or not isinstance(text,str) or not text.strip():return False
        self.transcript=text;return True
    def approve_edit(self,key,review_id,start,end,replacement,source_text):
        if key!=self.key or self.phase!='THINK' or self.transcript!=source_text or not isinstance(review_id,str) or not review_id.strip():return False
        if not isinstance(start,int) or not isinstance(end,int) or not 0<=start<end<=len(source_text) or not isinstance(replacement,str):return False
        self.approved.add((review_id,start,end,replacement,source_text));return True
    def correction(self,key,edit):
        return key==self.key and self.phase=='THINK' and self.transcript is not None and edit in self.approved
    def reply(self,key,text,edits=()):
        if key!=self.key or self.phase!='THINK' or self.transcript is None or not isinstance(text,str) or not text.strip():return False
        if any(not self.correction(key,e) for e in edits):return False
        self.phase='SPEAK';self.seq=0;return True
    def chunk(self,key,seq):
        if key!=self.key or self.phase!='SPEAK' or seq!=self.seq:return False
        self.seq+=1;return True
    def learn(self,key,event_id,verified):
        if key!=self.key or self.phase not in ('THINK','SPEAK') or self.transcript is None or verified is not True or not isinstance(event_id,str) or not event_id:return False
        e=(self.session,self.turn,event_id)
        if e in self.events:return False
        self.events.add(e);return True
    def close(self):
        self.invalidate();self.phase='CLOSED'
class Test(unittest.TestCase):
    def session(self):
        s=Session();self.assertTrue(s.open(1));k=s.speech(1,True,False);return s,k
    def thinking(self):
        s,k=self.session();self.assertTrue(s.pause(k));self.assertTrue(s.complete(k,True));return s,k
    def speaking(self):
        s,k=self.thinking();self.assertTrue(s.accept_transcript(k,'I read a book',True,True));self.assertTrue(s.reply(k,'Good.'));return s,k
    def test_echo(self):
        s,k=self.speaking();self.assertIsNone(s.speech(1,True,True));self.assertEqual(k,s.key)
    def test_pause_is_not_completion(self):
        s,k=self.session();self.assertTrue(s.pause(k));self.assertFalse(s.complete(k,None));self.assertFalse(s.reply(k,'x'))
    def test_same_turn_resume_stales_completion(self):
        s,k=self.session();s.pause(k);new=s.resume(k);self.assertEqual(k.turn,new.turn);s.pause(new);self.assertFalse(s.complete(k,True));self.assertTrue(s.complete(new,True))
    def test_late_transcript(self):
        s,k=self.thinking();new=s.resume(k);s.pause(new);s.complete(new,True);self.assertFalse(s.accept_transcript(k,'old',True,True))
    def test_unverified_transcript(self):
        s,k=self.thinking();self.assertFalse(s.accept_transcript(k,'x',True,False));self.assertFalse(s.reply(k,'x'));self.assertFalse(s.learn(k,'1',True))
    def test_exact_edit_binding(self):
        s,k=self.thinking();s.accept_transcript(k,'He go',True,True);self.assertTrue(s.approve_edit(k,'review',3,5,'goes','He go'))
        self.assertFalse(s.reply(k,'wrong',[('review',3,5,'went','He go')]))
        self.assertTrue(s.reply(k,'correct',[('review',3,5,'goes','He go')]))
    def test_barge_in(self):
        s,k=self.speaking();self.assertTrue(s.chunk(k,0));new=s.speech(1,True,False);self.assertNotEqual(k,new);self.assertFalse(s.chunk(k,1));self.assertFalse(s.reply(k,'stale'))
    def test_chunk_order(self):
        s,k=self.speaking();self.assertFalse(s.chunk(k,1));self.assertTrue(s.chunk(k,0));self.assertFalse(s.chunk(k,0))
    def test_memory_idempotence(self):
        s,k=self.thinking();s.accept_transcript(k,'x',True,True);self.assertFalse(s.learn(k,'a',False));self.assertTrue(s.learn(k,'a',True));self.assertFalse(s.learn(k,'a',True))
    def test_session_close(self):
        s,k=self.speaking();s.close();self.assertFalse(s.chunk(k,0));self.assertFalse(s.open(1));self.assertTrue(s.open(2));self.assertIsNone(s.speech(1,True,False))
    def test_stale_generation_fuzz(self):
        rng=random.Random(762);s,k=self.speaking()
        for i in range(10000):
            old=s.key
            new=s.speech(1,True,False);self.assertNotEqual(old,new)
            self.assertFalse(s.chunk(old,rng.randrange(10)));self.assertFalse(s.complete(old,True));self.assertFalse(s.accept_transcript(old,'late',True,True));self.assertFalse(s.learn(old,str(i),True))
            s.pause(new);s.complete(new,True);s.accept_transcript(new,'x',True,True);s.reply(new,'y')
if __name__=='__main__':
    start=time.monotonic();r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Test))
    print(json.dumps(dict(experiment='live_policy_regression',tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),stale_generation_trials=10000 if r.wasSuccessful() else None,elapsed_s=time.monotonic()-start,scope='standalone state machine only; no actual microphone playback or hardware flush',release_eligible=False)),flush=True)
    raise SystemExit(not r.wasSuccessful())
