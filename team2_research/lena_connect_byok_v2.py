"""BYOK contract for Lena Connect, research only.

The host app owns authenticated profile selection, provider registration,
credentials, network transport and billing controls. This module receives
a capability-limited callback, not an API key, URL or owner token.
Do not send user history, memory, or audio. No automatic provider fallback.
"""
import json,unittest,uuid
from lena_connect_v1 import Connect,Wikipedia,SearchUnavailable
from lena_knowledge_v2 import KnowledgeV2

class UserSearch:
    def __init__(self,provider_id,profile_id,search_callback):
        if not isinstance(provider_id,str) or not 1<=len(provider_id)<=64 or not callable(search_callback):
            raise ValueError('provider configuration')
        self.provider_id=provider_id
        self.profile_id=profile_id
        self._search=search_callback
    def search(self,query):
        # Callback must be bound by host to this user's selected credential.
        # Its only argument is the separately approved public query.
        return self._search(query)

class UserConnect:
    def __init__(self,authenticated_profile,*,max_calls=3):
        uuid.UUID(authenticated_profile)
        if type(max_calls) is not int or not 1<=max_calls<=20:
            raise ValueError('session budget')
        self.profile=authenticated_profile
        self.max_calls=max_calls
        self.calls_used=0
        self.current=None
        self.mode='offline'
        self.knowledge=KnowledgeV2()

    def configure(self,*,mode,provider=None):
        # No credentials in this object; do not auto-switch on failure.
        if mode not in ('offline','public','user_api'):
            raise ValueError('mode')
        if mode=='user_api':
            if not isinstance(provider,UserSearch) or provider.profile_id!=self.profile:
                raise ValueError('profile/provider mismatch')
            selected=provider
        else:
            if provider is not None:raise ValueError('unexpected provider')
            selected=Wikipedia() if mode=='public' else None
        # Drop old provider cache on every reconfiguration. Budget persists.
        self.current=Connect(selected,max_calls=self.max_calls) if selected is not None else None
        self.mode=mode

    def respond(self,text,*,final,confirmed,online,approved_query=None,external_charge_consent=False):
        known=self.knowledge.route(text,final=final,confirmed=confirmed)
        if known:return dict(status='local',reply=known['reply'],sources=[])
        if final is not True or confirmed is not True:
            return dict(status='unconfirmed',sources=[])
        if not online or self.current is None:
            return dict(status='offline',reply='We can continue offline. I cannot verify current facts.',sources=[])
        if self.mode=='user_api' and external_charge_consent is not True:
            return dict(status='provider_consent_required',sources=[],reply='Please approve the selected provider request.')
        before=self.current.calls
        self.current.max_calls=before+max(0,self.max_calls-self.calls_used)
        r=self.current.route(text,final=final,confirmed=confirmed,online=online,approved_query=approved_query)
        self.calls_used+=self.current.calls-before
        return r

class Tests(unittest.TestCase):
    def setUp(self):
        self.a=str(uuid.uuid4());self.b=str(uuid.uuid4())
        self.calls=[];self.c=UserConnect(self.a,max_calls=2)
    def provider(self,p,tag):
        def search(q):
            self.calls.append((tag,q))
            return [dict(title=tag,url='https://example.org/source',description='Synthetic source')]
        return UserSearch(tag,p,search)
    def ask(self,**kw):
        opts=dict(final=True,confirmed=True,online=True,approved_query='space exploration',external_charge_consent=True)
        opts.update(kw)
        return self.c.respond('Tell me about space',**opts)
    def test_default_offline(self):
        self.assertEqual(self.ask()['status'],'offline')
        self.assertEqual(self.calls,[])
    def test_user_binding(self):
        with self.assertRaises(ValueError):self.c.configure(mode='user_api',provider=self.provider(self.b,'other'))
        self.assertEqual(self.ask()['status'],'offline')
    def test_consent_and_minimal_query(self):
        self.c.configure(mode='user_api',provider=self.provider(self.a,'chosen'))
        self.assertEqual(self.ask(external_charge_consent=False)['status'],'provider_consent_required')
        self.assertEqual(self.calls,[])
        self.assertEqual(self.ask()['status'],'unverified_sources')
        self.assertEqual(self.calls,[('chosen','space exploration')])
    def test_switch_no_cache_leak_or_budget_reset(self):
        self.c.configure(mode='user_api',provider=self.provider(self.a,'first'))
        self.ask();self.assertEqual(self.ask()['status'],'cached_unverified')
        self.c.configure(mode='user_api',provider=self.provider(self.a,'second'))
        r=self.ask()
        self.assertEqual(r['sources'][0]['title'],'second')
        self.c.configure(mode='user_api',provider=self.provider(self.a,'third'))
        self.assertEqual(self.ask()['status'],'budget_exhausted')
        self.assertEqual(len(self.calls),2)
    def test_no_automatic_paid_fallback(self):
        def broken(q):raise SearchUnavailable('provider failed')
        self.c.configure(mode='user_api',provider=UserSearch('broken',self.a,broken))
        self.assertEqual(self.ask()['status'],'unavailable')
        self.c.configure(mode='offline')
        self.assertEqual(self.ask()['status'],'offline')
    def test_local_no_charge(self):
        self.c.configure(mode='user_api',provider=self.provider(self.a,'chosen'))
        r=self.c.respond('Explain present simple.',final=True,confirmed=True,online=True)
        self.assertEqual(r['status'],'local');self.assertEqual(self.calls,[])
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='lena_connect_byok_v2',tests=t.testsRun,passed=t.wasSuccessful(),owner_key_required=False,paid_requests=0,release_eligible=False,scope='mock host-owned search callback; app provider registry and credential storage not integrated; no arbitrary network endpoint')),flush=True)
    raise SystemExit(not t.wasSuccessful())
