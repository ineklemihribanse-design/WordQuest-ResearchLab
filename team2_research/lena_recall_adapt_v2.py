"""Research-only Recall V2 and Adapt V1. SQLite persistence, explicit opt-in,
isolated profile scopes, bounded learning evidence. Synthetic tests only.
Application auth, encrypted storage, secure erasure and Android are not implemented."""
import json,re,sqlite3,tempfile,time,unittest,uuid
from pathlib import Path
from lena_explicit_fact_memory import Memory,UNKNOWN,PATTERNS
TOPICS=('past','plural','opposite','comparative','meaning','articles','agreement','prepositions')
class Recall:
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=5,isolation_level='IMMEDIATE')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS profile(id TEXT PRIMARY KEY, consent INTEGER NOT NULL CHECK(consent=1));
        CREATE TABLE IF NOT EXISTS fact(profile TEXT REFERENCES profile(id) ON DELETE CASCADE,k TEXT,v TEXT,turn INTEGER,PRIMARY KEY(profile,k));
        CREATE TABLE IF NOT EXISTS attempt(profile TEXT REFERENCES profile(id) ON DELETE CASCADE,event TEXT,topic TEXT,correct INTEGER CHECK(correct IN(0,1)),created INTEGER,PRIMARY KEY(profile,event));
        """)
    def close(self):self.db.close()
    def consent(self,profile,*,explicit):
        if explicit is not True:return False
        uuid.UUID(profile)
        with self.db:self.db.execute('INSERT OR IGNORE INTO profile VALUES (?,1)',(profile,))
        return True
    def enabled(self,p):return self.db.execute('SELECT 1 FROM profile WHERE id=?',(p,)).fetchone() is not None
    def _memory(self,p):
        m=Memory()
        for k,v,t in self.db.execute('SELECT k,v,turn FROM fact WHERE profile=? ORDER BY turn,k',(p,)):
            if k in PATTERNS:m.facts[k]=(v,t);m.turn=max(m.turn,t)
        return m
    def observe(self,p,text,*,role,final,confirmed):
        # Acquire write lock before read/modify/write; prevents lost updates.
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if not self.enabled(p):return False
            m=self._memory(p);before=dict(m.facts)
            accepted=m.observe(text,role=role,final=final,confirmed=confirmed)
            # Persist explicit conflict invalidation even when observe returns false.
            for k,(v,t) in m.facts.items():
                if before.get(k)!=(v,t):
                    self.db.execute('INSERT INTO fact VALUES(?,?,?,?) ON CONFLICT(profile,k) DO UPDATE SET v=excluded.v,turn=excluded.turn',(p,k,v,t))
            return accepted
    def answer(self,p,q):
        if not self.enabled(p):return UNKNOWN
        return self._memory(p).answer(q)
    def attempt(self,p,event,topic,*,correct,verified,source):
        # Only externally verified exercise results; no ASR confidence or LLM guess.
        if verified is not True or source!='verified_exercise' or topic not in TOPICS or type(correct) is not bool:return False
        uuid.UUID(event)
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if not self.enabled(p):return False
            c=self.db.execute('INSERT OR IGNORE INTO attempt VALUES(?,?,?,?,?)',(p,event,topic,int(correct),int(time.time())))
            return c.rowcount==1
    def plan(self,p):
        if not self.enabled(p):return {'status':'no_consent','topics':[]}
        counts={t:(n,k) for t,n,k in self.db.execute('SELECT topic,count(*),sum(correct) FROM attempt WHERE profile=? GROUP BY topic',(p,))}
        # Conservative practice suggestion, not CEFR estimate. No diagnosis.
        enough=[(t,n,k) for t,(n,k) in counts.items() if n>=3]
        if not enough:return {'status':'insufficient_evidence','topics':[]}
        ranked=sorted(enough,key=lambda v:((v[2]+1)/(v[1]+2),-v[1],v[0]))
        return {'status':'practice_suggestions','topics':[{'topic':t,'verified_attempts':n,'correct':k,'priority':round(1-(k+1)/(n+2),4)} for t,n,k in ranked[:3]]}
    def export(self,p):
        if not self.enabled(p):return None
        return {'schema':1,'facts':{k:v for k,(v,t) in self._memory(p).facts.items() if v is not None},'attempts':[dict(event=e,topic=t,correct=bool(c),created=d) for e,t,c,d in self.db.execute('SELECT event,topic,correct,created FROM attempt WHERE profile=? ORDER BY created,event',(p,))]}
    def revoke(self,p,*,explicit):
        if explicit is not True:return False
        with self.db:
            self.db.execute('DELETE FROM profile WHERE id=?',(p,))
        return True
class Tests(unittest.TestCase):
    def setUp(self):
        self.w=tempfile.TemporaryDirectory();self.path=Path(self.w.name)/'research.sqlite'
        self.a=str(uuid.uuid4());self.b=str(uuid.uuid4());self.m=Recall(self.path)
    def tearDown(self):self.m.close();self.w.cleanup()
    def put(self,p,t,**kw):
        d=dict(role='user',final=True,confirmed=True);d.update(kw);return self.m.observe(p,t,**d)
    def reopen(self):self.m.close();self.m=Recall(self.path)
    def event(self,p,topic,correct,**kw):
        d=dict(verified=True,source='verified_exercise');d.update(kw);return self.m.attempt(p,str(uuid.uuid4()),topic,correct=correct,**d)
    def test_default_deny(self):
        self.assertFalse(self.m.consent(self.a,explicit=False));self.assertFalse(self.put(self.a,'I live in Bursa.'))
        self.assertFalse(self.event(self.a,'past',False));self.assertIsNone(self.m.export(self.a))
    def test_persistence(self):
        self.m.consent(self.a,explicit=True);self.assertTrue(self.put(self.a,'I live in Bursa.'));self.reopen()
        self.assertEqual(self.m.answer(self.a,'Where do I live?'),'You live in Bursa.')
    def test_isolation(self):
        for p,v in [(self.a,'Bursa'),(self.b,'Izmir')]:
            self.m.consent(p,explicit=True);self.put(p,'I live in '+v+'.')
        self.assertEqual(self.m.export(self.a)['facts'],{'city':'Bursa'})
        self.assertEqual(self.m.export(self.b)['facts'],{'city':'Izmir'})
    def test_conflict_persisted(self):
        self.m.consent(self.a,explicit=True);self.put(self.a,'I live in Bursa.')
        self.assertFalse(self.put(self.a,'I live in Izmir.'));self.reopen()
        self.assertEqual(self.m.answer(self.a,'Where do I live?'),UNKNOWN)
        self.assertTrue(self.put(self.a,'Actually, I live in Izmir.'))
        self.assertIn('Izmir',self.m.answer(self.a,'Where do I live?'))
    def test_unverified_denied(self):
        self.m.consent(self.a,explicit=True)
        self.assertFalse(self.put(self.a,'I live in Bursa.',role='assistant'))
        self.assertFalse(self.put(self.a,'I live in Bursa.',confirmed=False))
        self.assertFalse(self.event(self.a,'past',False,source='asr'))
        self.assertFalse(self.event(self.a,'past',False,verified=False))
        self.assertEqual(self.m.export(self.a)['attempts'],[])
    def test_plan_and_dedup(self):
        self.m.consent(self.a,explicit=True)
        for t,c in [('past',False),('plural',True)]:
            for _ in range(4):self.assertTrue(self.event(self.a,t,c))
        e=str(uuid.uuid4());self.assertTrue(self.m.attempt(self.a,e,'past',correct=False,verified=True,source='verified_exercise'))
        self.assertFalse(self.m.attempt(self.a,e,'past',correct=True,verified=True,source='verified_exercise'))
        self.assertEqual(self.m.plan(self.a)['topics'][0]['topic'],'past')
        self.assertEqual(self.m.plan(self.a)['topics'][0]['verified_attempts'],5)
    def test_insufficient(self):
        self.m.consent(self.a,explicit=True);self.event(self.a,'past',False)
        self.assertEqual(self.m.plan(self.a)['status'],'insufficient_evidence')
    def test_revoke_and_reconsent(self):
        self.m.consent(self.a,explicit=True);self.m.consent(self.b,explicit=True)
        self.put(self.a,'I live in Bursa.');self.put(self.b,'I live in Izmir.');self.event(self.a,'past',False)
        self.assertFalse(self.m.revoke(self.a,explicit=False));self.assertTrue(self.m.revoke(self.a,explicit=True))
        self.reopen();self.assertIsNone(self.m.export(self.a));self.m.consent(self.a,explicit=True)
        self.assertEqual(self.m.export(self.a)['facts'],{});self.assertEqual(self.m.export(self.a)['attempts'],[])
        self.assertIn('Izmir',self.m.answer(self.b,'Where do I live?'))
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='lena_recall_adapt_v2',tests=t.testsRun,passed=t.wasSuccessful(),release_eligible=False,scope='synthetic SQLite profile isolation, logical deletion, explicit consent, verified exercise suggestions; not encrypted device storage, authenticated app identity or validated CEFR')),flush=True)
    raise SystemExit(not t.wasSuccessful())
