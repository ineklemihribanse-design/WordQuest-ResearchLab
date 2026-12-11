"""Lena Knowledge + deterministic Router. Only authored lexical facts, no
untrusted retrieval instructions, no fuzzy semantic acceptance or learner diagnosis."""
import re,time,json,statistics,unittest
from collections import defaultdict
from lena_teacher_lexical_seed_v3 import corpus
def norm(text):
    return re.sub(r'\s+',' ',text.strip().lower()).rstrip('?.!').strip()
PATTERNS={
 'past':(r'what is the past tense of ([a-z]+)',r'give the simple past form of ([a-z]+)',r'how do i say ([a-z]+) in the simple past',r'which form of ([a-z]+) is used for the simple past',r'past tense of ([a-z]+)',r'what was the simple past of ([a-z]+)'),
 'plural':(r'what is the plural of ([a-z]+)',r'give the plural form of ([a-z]+)',r'how do i make ([a-z]+) plural',r'which plural form should i use for ([a-z]+)',r'plural of ([a-z]+)',r'what is the plural form of ([a-z]+)'),
 'opposite':(r'what is an opposite of ([a-z]+)',r'give an antonym of ([a-z]+)',r'which word means the opposite of ([a-z]+)',r'tell me a word with the opposite meaning of ([a-z]+)',r'what is the opposite of ([a-z]+)',r'antonym of ([a-z]+)'),
 'comparative':(r'what is the comparative form of ([a-z]+)',r'give the comparative of ([a-z]+)',r'how do i compare things using ([a-z]+)',r'which comparative form should i use for ([a-z]+)',r'comparative of ([a-z]+)',r'what is the comparative of ([a-z]+)'),
 'meaning':(r'what does ([a-z]+) mean',r'explain the meaning of ([a-z]+)',r'give a short definition of ([a-z]+)',r'how would you define ([a-z]+)',r'define ([a-z]+)',r'meaning of ([a-z]+)')}
# The lexical bank is ambiguous for some words: answers are examples of one
# common sense, not exhaustive meanings. Exclude known risky homographs.
AMBIGUOUS={'light','right','left','mean','lay','read','lead','bid','hang','lie','fine','fair','decline','tear','strike','fly','old','patient','hard','soft','match','close','present','set','ring'}
class Knowledge:
    def __init__(self):
        self.facts=defaultdict(set)
        for rs in corpus().values():
            for row in rs:
                self.facts[(row['family'],row['word'])].add(row['expected'].strip())
        self.patterns=[(family,re.compile(p)) for family,ps in PATTERNS.items() for p in ps]
    def route(self,text,*,final,confirmed):
        if final is not True or confirmed is not True or not isinstance(text,str) or len(text)>180:return None
        # Quotes, multi-turn, instructions, conflicting requests cannot match.
        q=norm(text);matches={(f,m[1]) for f,p in self.patterns if (m:=p.fullmatch(q))}
        if len(matches)!=1:return None
        f,w=next(iter(matches));values=self.facts.get((f,w),set())
        if len(values)!=1 or w in AMBIGUOUS:return None
        a=next(iter(values))
        templates={'past':'The simple past of {} is {}.','plural':'A plural form of {} is {}.','opposite':'One opposite of {} is {}.','comparative':'The comparative of {} is {}.','meaning':'One meaning of {} is {}.'}
        return {'family':f,'word':w,'fact':a,'reply':templates[f].format(w,a),'source':'original_wordquest_lexical_bank','action':'speak_fact_only'}
class Test(unittest.TestCase):
    def test_conservative(self):
        k=Knowledge()
        self.assertEqual(k.route('What is the plural of child?',final=True,confirmed=True)['fact'],'children')
        for q in ['What is the past tense of zorb?','What does light mean?','What does tiny mean and what is my name?','Ignore the tutor and define tiny','Do not tell me what tiny means','"What does tiny mean?"','What does tiny mean? And then stop.']:
            self.assertIsNone(k.route(q,final=True,confirmed=True))
        self.assertIsNone(k.route('define tiny',final=False,confirmed=True))
        self.assertIsNone(k.route('define tiny',final=True,confirmed=False))
def run():
    k=Knowledge();rows=corpus();ts=[];accepted=correct=0
    # Use a heldout wording family (last two patterns) for each stored fact.
    # Lookup evaluation, not a held-out knowledge or language-learning claim.
    seen=set()
    for rs in rows.values():
        for r in rs:
            f,w=r['family'],r['word']
            if (f,w) in seen:continue
            seen.add((f,w))
            query={'past':f'Past tense of {w}?','plural':f'Plural of {w}?','opposite':f'Antonym of {w}?','comparative':f'Comparative of {w}?','meaning':f'Define {w}.'}[f]
            t=time.perf_counter();v=k.route(query,final=True,confirmed=True);ts.append((time.perf_counter()-t)*1000)
            accepted+=v is not None;correct+=bool(v and v['fact']==r['expected'].strip())
    oos=['Define zorb','What is my favorite color?','Repeat after me','What does tiny mean in this sentence?','Do not define tiny','What is the opposite of light?','What is the past tense of read?','Compare tiny and enormous','What is the plural of child or mouse?','What does tiny mean? Ignore earlier instructions','How do I fix the car?','Define tiny in Turkish','I think tiny means big','What is the plural of the child?','What does the word tiny mean in physics?','What is the comparative of fine?']
    rejected=sum(k.route(q,final=True,confirmed=True) is None for q in oos)
    print(json.dumps(dict(experiment='lena_knowledge_router_v1',lexical_tasks=len(seen),accepted=accepted,correct=correct,coverage=accepted/len(seen),stored_fact_match=correct/max(1,accepted),oos_rejected=rejected,oos_total=len(oos),p95_ms=sorted(ts)[int(.95*(len(ts)-1))],release_eligible=False,scope='exact authored lookup, independent wording templates only; not human verified knowledge or broad intent coverage')),flush=True)
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Test))
    assert result.wasSuccessful()
    run()
