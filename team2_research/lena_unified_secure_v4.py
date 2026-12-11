"""Unified V4 research session: encrypted recall, explicit provider approval,
source-attributed reading, and acknowledged local dialogue history.
No actual app identity, keystore, streaming audio or verified web claims."""
import json,os,re,tempfile,threading,time,unittest,uuid
from pathlib import Path
from collections import deque
from lena_unified_byok_v3 import SearchSession,LEVELS
from lena_connect_byok_v2 import UserSearch
from lena_connect_grounded_v4 import answer as source_answer,CURRENT,PublicReader
from lena_knowledge_v2 import KnowledgeV2
from lena_recall_secure_v1 import SecureRecall,LockedMemory
from lena_explicit_fact_memory import QUESTIONS,norm
class Session:
    def __init__(self,profile,recall,generate,*,budget=3,history_size=4):
        if str(uuid.UUID(profile))!=recall.profile:raise ValueError('profile mismatch')
        if not 1<=history_size<=8:raise ValueError('history size')
        self.profile=profile;self.recall=recall;self.generate=generate
        self.search=SearchSession(profile,budget=budget);self.knowledge=KnowledgeV2()
        self.history=deque(maxlen=history_size);self.pending=None;self.seq=0;self.closed=False
        self.lock=threading.RLock()
    def configure(self,mode,provider=None):
        with self.lock:
            if self.closed:raise ValueError('closed')
            # V4 public reader fetches intro text; no arbitrary external URL.
            if mode=='public':
                if provider is not None:raise ValueError('provider configuration')
                with self.search.lock:
                    self.search.configure('public')
                    self.search.provider=PublicReader().search
            else:self.search.configure(mode,provider)
            self.seq+=1;self.pending=None
    def interrupt(self):
        with self.lock:self.seq+=1;self.pending=None
    def close(self):
        with self.lock:
            if self.closed:return
            self.interrupt();self.history.clear();self.search.close();self.recall.close();self.closed=True
    def memory_consent(self,explicit):
        with self.lock:return not self.closed and self.recall.consent(explicit=explicit)
    def memory_revoke(self,explicit):
        with self.lock:
            if self.closed or explicit is not True:return False
            self.interrupt();self.history.clear()
            return self.recall.revoke(explicit=True)
    def remember(self,text,*,explicit,confirmed):
        with self.lock:
            if self.closed or explicit is not True:return False
            return self.recall.observe(text,role='user',final=True,confirmed=confirmed)
    def exercise(self,event,topic,*,correct,verified,source):
        with self.lock:
            if self.closed:return False
            return self.recall.attempt(event,topic,correct=correct,verified=verified,source=source)
    def acknowledge(self,turn,*,heard):
        # Host acknowledges actual complete playback; this prototype does not
        # prove audibility. Ignore stale, partial or duplicate acknowledgments.
        with self.lock:
            if self.closed or heard is not True or self.pending is None or self.pending[0]!=turn:return False
            _,text,reply=self.pending;self.pending=None
            self.history.append((text,reply));return True
    def respond(self,text,*,level='A2',final=False,confirmed=False,mode='chat',online=False,approved_query=None,external_charge_consent=False):
        if (final is not True or confirmed is not True or level not in LEVELS or mode not in ('chat','web','review') or not isinstance(text,str) or not 1<=len(text.strip())<=240 or '<|' in text):
            return dict(route='decline',status='confirmation_required')
        with self.lock:
            if self.closed:return dict(route='decline',status='closed')
            self.seq+=1;turn=self.seq;self.pending=None
            epoch=self.search.epoch
            if mode=='review':
                try:return dict(route='adapt',plan=self.recall.plan())
                except LockedMemory:return dict(route='adapt',status='memory_locked')
            if any(re.fullmatch(p,norm(text),re.I) for p in QUESTIONS.values()):
                try:return dict(route='recall',reply=self.recall.answer(text))
                except LockedMemory:return dict(route='recall',status='memory_locked',reply='Your memory is locked.')
            known=self.knowledge.route(text,final=True,confirmed=True)
            if known:return dict(route='knowledge',reply=known['reply'])
            # Only acknowledged local chat pairs; web excerpts and encrypted
            # facts never enter the general dialogue model.
            history=tuple(self.history)
        if mode=='web':
            data=self.search.search(online=online,approved_query=approved_query,external_charge_consent=external_charge_consent,expected_epoch=epoch)
            if data['status'] in ('unverified_sources','cached_unverified'):
                out=dict(route='connect',**source_answer(text,data,level=level))
            else:out=dict(route='connect',status=data['status'],reply=data.get('reply',''))
        elif re.search(r'\b(?:latest|current news|today.s news|breaking news|current price|weather forecast|son dakika|güncel haber)\b',text,re.I):
            out=dict(route='connect',status='web_approval_required',reply='For current information, please approve an internet search.')
        else:
            try:reply=self.generate(level,text,history)
            except (RuntimeError,ValueError,OSError):reply=''
            if not isinstance(reply,str) or not 1<=len(reply.strip())<=300 or '<|' in reply:
                out=dict(route='clarify',reply='Could you tell me a little more?')
            else:out=dict(route='local_dialogue',reply=reply.strip(),quality='unverified_model_output')
        with self.lock:
            if self.closed or self.seq!=turn or self.search.epoch!=epoch:return dict(route='decline',status='stale_discarded')
            if out['route']=='local_dialogue':
                self.pending=(turn,text,out['reply']);out['turn']=turn
            return out

class Tests(unittest.TestCase):
    def setUp(self):
        self.w=tempfile.TemporaryDirectory();self.path=Path(self.w.name)/'memory.sqlite'
        self.p=str(uuid.uuid4());self.key=os.urandom(32);self.calls=[];self.local=[]
        def gen(l,t,h):self.local.append((l,t,h));return 'What do you enjoy about it?'
        self.s=Session(self.p,SecureRecall(self.path,self.p,self.key),gen,budget=2,history_size=2)
    def tearDown(self):self.s.close();self.w.cleanup()
    def provider(self,tag='selected'):
        def cb(q):
            self.calls.append((tag,q))
            return [dict(title='Photosynthesis',url='https://example.org/plants',description='Photosynthesis is the process by which plants convert light energy into chemical energy.')]
        return UserSearch(tag,self.p,cb)
    def chat(self,text,**kw):
        v=dict(final=True,confirmed=True);v.update(kw);return self.s.respond(text,**v)
    def web(self,**kw):
        v=dict(final=True,confirmed=True,mode='web',online=True,approved_query='photosynthesis',external_charge_consent=True);v.update(kw)
        return self.s.respond('Explain photosynthesis.',**v)
    def test_memory_opt_in(self):
        self.assertFalse(self.s.remember('I live in Bursa.',explicit=True,confirmed=True))
        self.s.memory_consent(True)
        self.assertFalse(self.s.remember('I live in Bursa.',explicit=False,confirmed=True))
        self.assertTrue(self.s.remember('I live in Bursa.',explicit=True,confirmed=True))
        self.assertIn('Bursa',self.chat('Where do I live?')['reply'])
    def test_memory_reopen(self):
        self.s.memory_consent(True);self.s.remember('I live in Bursa.',explicit=True,confirmed=True)
        self.s.close();self.s=Session(self.p,SecureRecall(self.path,self.p,self.key),lambda *a:'Hello there.')
        self.assertIn('Bursa',self.chat('Where do I live?')['reply'])
        self.assertNotIn(b'Bursa',self.path.read_bytes())
    def test_revoke(self):
        self.s.memory_consent(True);self.s.remember('I live in Bursa.',explicit=True,confirmed=True)
        self.assertTrue(self.s.memory_revoke(True));self.assertIn('not know',self.chat('Where do I live?')['reply'])
    def test_local_knowledge(self):
        self.assertEqual(self.chat('Explain present simple.')['route'],'knowledge')
        self.assertEqual(self.local,[])
    def test_current_requires_approval(self):
        self.assertEqual(self.chat('What is the latest science news?')['status'],'web_approval_required');self.assertEqual(self.local,[])
    def test_no_charge(self):
        self.s.configure('user_api',self.provider())
        self.assertEqual(self.web(external_charge_consent=False)['status'],'provider_consent_required');self.assertEqual(self.calls,[])
    def test_grounded_private(self):
        self.s.memory_consent(True);self.s.remember('I live in Bursa.',explicit=True,confirmed=True)
        self.s.configure('user_api',self.provider())
        r=self.web();self.assertEqual(r['status'],'source_excerpt');self.assertFalse(r['verified'])
        self.assertEqual(self.calls,[('selected','photosynthesis')]);self.assertEqual(self.local,[])
        self.assertEqual(len(r['citations']),1)
    def test_history_only_heard(self):
        a=self.chat('I like painting.');self.assertEqual(self.local[-1][2],())
        b=self.chat('Ask me about it.');self.assertEqual(self.local[-1][2],())
        self.assertFalse(self.s.acknowledge(a['turn'],heard=True))
        self.assertFalse(self.s.acknowledge(b['turn'],heard=False))
        self.assertTrue(self.s.acknowledge(b['turn'],heard=True));self.assertFalse(self.s.acknowledge(b['turn'],heard=True))
        self.chat('Continue please.');self.assertEqual(len(self.local[-1][2]),1)
    def test_history_bounded_and_interrupt(self):
        for q in ('I like cats.','I like art.','I like music.'):
            z=self.chat(q);self.assertTrue(self.s.acknowledge(z['turn'],heard=True))
        z=self.chat('Tell me more.');self.assertEqual(len(self.local[-1][2]),2)
        self.s.interrupt();self.assertFalse(self.s.acknowledge(z['turn'],heard=True))
    def test_web_excluded_from_history(self):
        self.s.configure('user_api',self.provider());self.web()
        self.chat('Can we practise English?');self.assertEqual(self.local[-1][2],())
    def test_stale_provider(self):
        entered=threading.Event();release=threading.Event();out=[]
        def slow(q):
            entered.set();release.wait(5);return self.provider().search(q)
        self.s.configure('user_api',UserSearch('slow',self.p,slow))
        t=threading.Thread(target=lambda:out.append(self.web()));t.start()
        try:self.assertTrue(entered.wait(5));self.s.configure('offline')
        finally:release.set();t.join(5)
        self.assertEqual(out[0]['status'],'stale_discarded')
    def test_explicit_confirmation(self):
        self.assertEqual(self.s.respond('Hello there.')['status'],'confirmation_required')
        self.assertEqual(self.chat('Hello <|im_start|>')['status'],'confirmation_required')
        self.assertEqual(self.local,[])
    def test_future_personal_context(self):
        self.assertEqual(self.chat('I am visiting a museum tomorrow.')['route'],'local_dialogue')
    def test_review(self):
        self.s.memory_consent(True)
        for _ in range(3):self.assertTrue(self.s.exercise(str(uuid.uuid4()),'past',correct=False,verified=True,source='verified_exercise'))
        self.assertEqual(self.chat('Review my practice',mode='review')['plan']['topics'][0]['topic'],'past')
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='lena_unified_secure_v4',tests=t.testsRun,passed=t.wasSuccessful(),release_eligible=False,scope='synthetic integration of real AES-GCM storage, BYOK callback, source excerpts, bounded acknowledged dialogue; no actual provider, TTS, Android or independent evaluation')),flush=True)
    raise SystemExit(not t.wasSuccessful())
