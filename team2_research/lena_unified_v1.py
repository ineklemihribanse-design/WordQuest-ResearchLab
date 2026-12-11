"""Unified research text dispatch: explicit modes; no automatic external calls.
Memory is read only for known explicit recall questions. Unverified web excerpts
are never injected into the local model's instructions. No Android, no actual TTS."""
import json,re,tempfile,unittest,uuid
from pathlib import Path
from lena_connect_v1 import Connect,Fake
from lena_knowledge_v2 import KnowledgeV2
from lena_explicit_fact_memory import QUESTIONS,norm,UNKNOWN
from lena_recall_adapt_v2 import Recall
LEVELS=('A1','A2','B1','B2','C1','C2','YDS')
class Unified:
    def __init__(self,connect,recall,generate):
        self.connect=connect;self.recall=recall;self.generate=generate;self.knowledge=KnowledgeV2()
    def respond(self,text,*,profile,level,final,confirmed,mode='chat',online=False,approved_query=None):
        if final is not True or confirmed is not True or not isinstance(text,str) or not 1<=len(text.strip())<=240 or level not in LEVELS or mode not in ('chat','web','review'):
            return dict(route='decline',reply='Please confirm your request.',sources=[])
        if mode=='review':
            return dict(route='adapt',plan=self.recall.plan(profile),sources=[])
        # Web mode requires separate confirmed query. Local route can still work
        # without network; failure never silently becomes invented current news.
        if mode=='web':
            result=self.connect.route(text,final=True,confirmed=True,online=online,approved_query=approved_query)
            return dict(route='connect',**result)
        q=norm(text)
        if any(re.fullmatch(p,q,re.I) for p in QUESTIONS.values()):
            return dict(route='recall',reply=self.recall.answer(profile,text),sources=[])
        known=self.knowledge.route(text,final=True,confirmed=True)
        if known:return dict(route='knowledge',reply=known['reply'],sources=[])
        try:reply=self.generate(level,text)
        except (RuntimeError,ValueError,OSError):reply=''
        if not isinstance(reply,str) or not 1<=len(reply.strip())<=300 or '<|' in reply:
            return dict(route='clarify',reply='Could you tell me a little more?',sources=[])
        return dict(route='local_dialogue',reply=reply.strip(),sources=[],quality='unverified_model_output')
class Tests(unittest.TestCase):
    def setUp(self):
        self.w=tempfile.TemporaryDirectory();self.mem=Recall(Path(self.w.name)/'recall.sqlite');self.p=str(uuid.uuid4());self.provider=Fake();self.calls=[]
        def generate(l,q):self.calls.append((l,q));return 'What would you like to discuss?'
        self.u=Unified(Connect(self.provider),self.mem,generate)
    def tearDown(self):self.mem.close();self.w.cleanup()
    def call(self,q,**kw):
        opts=dict(profile=self.p,level='A2',final=True,confirmed=True);opts.update(kw)
        return self.u.respond(q,**opts)
    def test_offline(self):
        self.assertEqual(self.call('Explain present simple.')['route'],'knowledge')
        self.assertEqual(self.call('What is my favourite fruit?')['reply'],UNKNOWN)
        self.assertEqual(self.call('Tell me about movies.')['route'],'local_dialogue')
        self.assertEqual(len(self.calls),1);self.assertEqual(self.provider.queries,[])
    def test_memory(self):
        self.mem.consent(self.p,explicit=True)
        self.mem.observe(self.p,'My favourite fruit is pear.',role='user',final=True,confirmed=True)
        self.assertIn('pear',self.call('What is my favourite fruit?')['reply'])
        self.assertEqual(self.call('What is my favourite fruit?',profile=str(uuid.uuid4()))['reply'],UNKNOWN)
        self.assertEqual(self.calls,[])
    def test_web(self):
        self.assertEqual(self.call('Latest science news',mode='web',online=True)['status'],'offline_or_consent_required')
        r=self.call('Latest science news',mode='web',online=True,approved_query='science news')
        self.assertEqual(r['status'],'unverified_sources')
        self.assertEqual(self.provider.queries,['science news']);self.assertEqual(self.calls,[])
    def test_review(self):
        self.assertEqual(self.call('Review my practice',mode='review')['plan']['status'],'no_consent')
    def test_unconfirmed(self):
        self.assertEqual(self.call('Search news',mode='web',online=True,approved_query='news',confirmed=False)['route'],'decline')
        self.assertEqual(self.provider.queries,[]);self.assertEqual(self.calls,[])
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='lena_unified_v1',tests=t.testsRun,passed=t.wasSuccessful(),release_eligible=False,scope='synthetic local routing and mocked provider/model; separate real search and model tests, no voice or device integration')),flush=True)
    raise SystemExit(not t.wasSuccessful())
