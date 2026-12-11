"""Recall Secure V1: authenticated encryption of per-profile facts and exercise
records. Host provides a 32-byte key for the authenticated profile. Research
prototype; no Android Keystore, secure erase, backup or rollback prevention."""
import json,os,sqlite3,tempfile,time,unittest,uuid
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
from lena_explicit_fact_memory import Memory,UNKNOWN
from lena_recall_adapt_v2 import TOPICS

class LockedMemory(RuntimeError):pass
class SecureRecall:
    def __init__(self,path,profile,key):
        self.profile=str(uuid.UUID(profile))
        if not isinstance(key,bytes) or len(key)!=32:raise ValueError('256-bit key required')
        self.aead=AESGCM(key);self.aad=('wordquest/recall/v1/'+self.profile).encode()
        self.db=sqlite3.connect(path,timeout=5,isolation_level='IMMEDIATE')
        self.db.execute('PRAGMA secure_delete=ON')
        self.db.execute('CREATE TABLE IF NOT EXISTS secure_recall(profile TEXT PRIMARY KEY,nonce BLOB NOT NULL,blob BLOB NOT NULL)')
        self.db.commit()
    def close(self):self.db.close()
    def _load(self):
        row=self.db.execute('SELECT nonce,blob FROM secure_recall WHERE profile=?',(self.profile,)).fetchone()
        if row is None:return None
        try:
            value=json.loads(self.aead.decrypt(row[0],row[1],self.aad))
            if value['schema']!=1 or not isinstance(value['facts'],dict) or not isinstance(value['attempts'],dict):raise ValueError('schema')
            return value
        except (InvalidTag,ValueError,KeyError,TypeError) as e:raise LockedMemory('memory authentication failed') from e
    def _save(self,value):
        raw=json.dumps(value,separators=(',',':'),ensure_ascii=False).encode()
        if len(raw)>2*1024*1024:raise ValueError('memory limit')
        nonce=os.urandom(12);blob=self.aead.encrypt(nonce,raw,self.aad)
        self.db.execute('INSERT INTO secure_recall VALUES(?,?,?) ON CONFLICT(profile) DO UPDATE SET nonce=excluded.nonce,blob=excluded.blob',(self.profile,nonce,blob))
    def consent(self,*,explicit):
        if explicit is not True:return False
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self._load() is None:self._save(dict(schema=1,facts={},attempts={}))
        return True
    def _memory(self,d):
        m=Memory()
        for k,v in d['facts'].items():
            m.facts[k]=tuple(v);m.turn=max(m.turn,v[1])
        return m
    def observe(self,text,*,role,final,confirmed):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE');d=self._load()
            if d is None:return False
            m=self._memory(d);before=dict(m.facts)
            ok=m.observe(text,role=role,final=final,confirmed=confirmed)
            if before!=m.facts:
                d['facts']=dict(m.facts);self._save(d)
            return ok
    def answer(self,q):
        d=self._load()
        return UNKNOWN if d is None else self._memory(d).answer(q)
    def attempt(self,event,topic,*,correct,verified,source):
        if verified is not True or source!='verified_exercise' or topic not in TOPICS or type(correct) is not bool:return False
        event=str(uuid.UUID(event))
        with self.db:
            self.db.execute('BEGIN IMMEDIATE');d=self._load()
            if d is None or event in d['attempts'] or len(d['attempts'])>=10000:return False
            d['attempts'][event]=dict(topic=topic,correct=correct,created=int(time.time()));self._save(d);return True
    def plan(self):
        d=self._load()
        if d is None:return dict(status='no_consent',topics=[])
        counts={}
        for v in d['attempts'].values():
            n,k=counts.get(v['topic'],(0,0));counts[v['topic']]=(n+1,k+int(v['correct']))
        items=sorted([(t,n,k) for t,(n,k) in counts.items() if n>=3],key=lambda x:((x[2]+1)/(x[1]+2),-x[1],x[0]))
        return dict(status='practice_suggestions' if items else 'insufficient_evidence',topics=[dict(topic=t,verified_attempts=n,correct=k,priority=round(1-(k+1)/(n+2),4)) for t,n,k in items[:3]])
    def export(self):
        d=self._load()
        if d is None:return None
        return dict(schema=1,facts={k:v[0] for k,v in d['facts'].items() if v[0] is not None},attempts=[dict(event=e,**v) for e,v in d['attempts'].items()])
    def revoke(self,*,explicit):
        if explicit is not True:return False
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self._load() # fail closed if the host selected a wrong key
            self.db.execute('DELETE FROM secure_recall WHERE profile=?',(self.profile,))
        return True

class Tests(unittest.TestCase):
    def setUp(self):
        self.w=tempfile.TemporaryDirectory();self.path=Path(self.w.name)/'secure.sqlite';self.a=str(uuid.uuid4());self.b=str(uuid.uuid4());self.key=os.urandom(32);self.m=SecureRecall(self.path,self.a,self.key)
    def tearDown(self):self.m.close();self.w.cleanup()
    def put(self,text,**kw):
        v=dict(role='user',final=True,confirmed=True);v.update(kw);return self.m.observe(text,**v)
    def enable(self):self.assertTrue(self.m.consent(explicit=True))
    def test_default_deny(self):
        self.assertFalse(self.m.consent(explicit=False));self.assertFalse(self.put('I live in Bursa.'));self.assertIsNone(self.m.export())
    def test_roundtrip_no_plaintext(self):
        self.enable();self.assertTrue(self.put('My favourite fruit is dragonfruit.'))
        self.m.close();self.assertNotIn(b'dragonfruit',self.path.read_bytes())
        self.m=SecureRecall(self.path,self.a,self.key);self.assertIn('dragonfruit',self.m.answer('What is my favourite fruit?'))
    def test_wrong_key(self):
        self.enable();self.put('I live in Bursa.')
        other=SecureRecall(self.path,self.a,os.urandom(32))
        try:
            with self.assertRaises(LockedMemory):other.export()
            with self.assertRaises(LockedMemory):other.consent(explicit=True)
        finally:other.close()
        self.assertIn('Bursa',self.m.answer('Where do I live?'))
    def test_profile_binding(self):
        self.enable();self.put('I live in Bursa.')
        other=SecureRecall(self.path,self.b,self.key)
        try:
            self.assertIsNone(other.export())
            with self.m.db:
                self.m.db.execute('INSERT INTO secure_recall SELECT ?,nonce,blob FROM secure_recall WHERE profile=?',(self.b,self.a))
            with self.assertRaises(LockedMemory):other.export()
        finally:other.close()
    def test_ciphertext_tamper(self):
        self.enable()
        n,b=self.m.db.execute('SELECT nonce,blob FROM secure_recall').fetchone()
        with self.m.db:self.m.db.execute('UPDATE secure_recall SET blob=? WHERE profile=?',(bytes([b[0]^1])+b[1:],self.a))
        with self.assertRaises(LockedMemory):self.m.export()
    def test_conflict_and_nonce(self):
        self.enable();self.put('I live in Bursa.')
        n=self.m.db.execute('SELECT nonce FROM secure_recall').fetchone()[0]
        self.assertFalse(self.put('I live in Izmir.'));self.assertEqual(self.m.answer('Where do I live?'),UNKNOWN)
        self.assertNotEqual(n,self.m.db.execute('SELECT nonce FROM secure_recall').fetchone()[0])
        self.assertTrue(self.put('Actually, I live in Izmir.'));self.assertIn('Izmir',self.m.answer('Where do I live?'))
    def test_untrusted_inputs(self):
        self.enable();self.assertFalse(self.put('I live in Bursa.',role='assistant'));self.assertFalse(self.put('I live in Bursa.',confirmed=False))
        self.assertFalse(self.m.attempt(str(uuid.uuid4()),'past',correct=False,verified=True,source='asr'))
        self.assertEqual(self.m.export()['facts'],{})
    def test_adapt(self):
        self.enable();event=str(uuid.uuid4())
        for t in ('past','plural'):
            for _ in range(3):self.assertTrue(self.m.attempt(str(uuid.uuid4()),t,correct=t=='plural',verified=True,source='verified_exercise'))
        self.assertTrue(self.m.attempt(event,'past',correct=False,verified=True,source='verified_exercise'))
        self.assertFalse(self.m.attempt(event,'past',correct=True,verified=True,source='verified_exercise'))
        self.assertEqual(self.m.plan()['topics'][0]['topic'],'past')
    def test_revoke(self):
        self.enable();self.put('I live in Bursa.')
        self.assertFalse(self.m.revoke(explicit=False));self.assertTrue(self.m.revoke(explicit=True));self.assertIsNone(self.m.export())
        self.enable();self.assertEqual(self.m.export()['facts'],{})
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment='lena_recall_secure_v1',tests=t.testsRun,passed=t.wasSuccessful(),cipher='AES-256-GCM',release_eligible=False,scope='synthetic encrypted SQLite profile payloads; host-supplied key, no Android Keystore, secure erasure, rollback protection or authenticated app integration')),flush=True)
    raise SystemExit(not t.wasSuccessful())
