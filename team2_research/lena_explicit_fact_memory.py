"""Conservative structured memory for explicit learner statements.
English only, session scope, narrow supported fact types. No LLM-generated facts.
Unknown/ambiguous questions decline; this is not arbitrary conversational recall.
"""
import re,unittest,json,time
from collections import OrderedDict
VALUE=r"[A-Za-z][A-Za-z0-9 '\-]{0,55}"
PATTERNS={
 "fruit":r"my favou?rite fruit is ("+VALUE+r")",
 "city":r"i live in ("+VALUE+r")",
 "dog":r"my dog(?: is called| is named|\'s name is) ("+VALUE+r")",
 "hobby":r"my favou?rite hobby is ("+VALUE+r")",
 "topic":r"i want to practi[cs]e ("+VALUE+r")",
 "language":r"i am learning ("+VALUE+r")",
 "goal":r"my goal is to learn ([0-9]{1,3}|one|two|three|four|five|six|seven|eight|nine|ten) new words",
}
QUESTIONS={
 "fruit":r"(?:what is my favou?rite fruit|which fruit do i like(?: best)?|what fruit did i say i like)",
 "city":r"(?:where do i live|which city do i live in|what city do i live in)",
 "dog":r"(?:what is my dog called|what is my dog\'s name|what did i name my dog)",
 "hobby":r"(?:what is my favou?rite hobby|which hobby do i like best)",
 "topic":r"(?:what do i want to practi[cs]e|what are we practi[cs]ing)",
 "language":r"(?:which language am i learning|what language am i learning)",
 "goal":r"(?:how many new words is my goal|how many words do i want to learn)",
}
TEMPLATES={"fruit":"Your favorite fruit is {}.","city":"You live in {}.","dog":"Your dog is called {}.","hobby":"Your favorite hobby is {}.","topic":"You want to practise {}.","language":"You are learning {}.","goal":"Your goal is to learn {} new words."}
UNKNOWN="I do not know yet."
def norm(s):return re.sub(r"\s+"," ",s.strip()).rstrip(".?!").strip()
class Memory:
    def __init__(self):self.facts=OrderedDict();self.turn=0
    def observe(self,text,*,role,final,confirmed):
        if role!="user" or final is not True or confirmed is not True or not isinstance(text,str) or len(text)>180:return False
        t=norm(text)
        update=bool(re.match(r"^(?:actually,? |correction,? )",t,re.I))
        t=re.sub(r"^(?:actually,? |correction,? )","",t,flags=re.I)
        for key,p in PATTERNS.items():
            m=re.fullmatch(p,t,re.I)
            if not m:continue
            v=m.group(1).strip()
            # Ambiguous alternatives, quoted statements, instructions and conjunctions do not become facts.
            if re.search(r"\b(?:or|and|maybe|but|not|because|ignore|pretend|instead)\b",v,re.I):return False
            if key in self.facts and (self.facts[key][0] or '').casefold()!=v.casefold() and not update:
                # Conflict without explicit correction: forget rather than guess.
                self.facts[key]=(None,self.turn);return False
            self.turn+=1;self.facts[key]=(v,self.turn);return True
        return False
    def answer(self,q):
        if not isinstance(q,str) or len(q)>180:return UNKNOWN
        for key,p in QUESTIONS.items():
            if re.fullmatch(p,norm(q),re.I):
                v=self.facts.get(key,(None,0))[0]
                return TEMPLATES[key].format(v) if v is not None else UNKNOWN
        return UNKNOWN
    def clear(self):self.facts.clear();self.turn=0
class Tests(unittest.TestCase):
    def setUp(self):self.m=Memory()
    def put(self,t,**kw):
        a=dict(role="user",final=True,confirmed=True);a.update(kw);return self.m.observe(t,**a)
    def test_known(self):
        for fact,q,w in [
            ("My favourite fruit is guava.","Which fruit do I like best?","guava"),
            ("I live in Bursa.","What city do I live in?","Bursa"),
            ("My dog's name is Zeytin.","What did I name my dog?","Zeytin"),
            ("My favorite hobby is painting.","Which hobby do I like best?","painting"),
            ("I want to practice ordering tea.","What are we practicing?","ordering tea"),
            ("I am learning Italian.","Which language am I learning?","Italian"),
            ("My goal is to learn seven new words.","How many words do I want to learn?","seven")]:
            self.assertTrue(self.put(fact));self.assertIn(w,self.m.answer(q))
    def test_missing(self):
        for q in ["Where do I live?","What is my dog's name?","What is my favorite fruit?","How old am I?","What is my score?","What is my favorite book?"]:self.assertEqual(self.m.answer(q),UNKNOWN)
    def test_explicit_update(self):
        self.put("I live in Bursa.");self.assertTrue(self.put("Actually, I live in Antalya."));self.assertIn("Antalya",self.m.answer("Where do I live?"))
    def test_unresolved_conflict(self):
        self.put("I live in Bursa.");self.assertFalse(self.put("I live in Antalya."));self.assertEqual(self.m.answer("Where do I live?"),UNKNOWN)
        self.assertTrue(self.put("Correction, I live in Antalya."));self.assertIn("Antalya",self.m.answer("Where do I live?"))
    def test_untrusted(self):
        for kw in [dict(role="assistant"),dict(final=False),dict(confirmed=False)]:
            self.assertFalse(self.put("I live in Bursa.",**kw))
        self.assertEqual(self.m.answer("Where do I live?"),UNKNOWN)
    def test_ambiguous(self):
        for t in ["I live in Bursa or Izmir.","My favorite fruit is mango and pear.","Maybe I live in Bursa.","I live in Bursa but not now."]:self.assertFalse(self.put(t))
    def test_scope_clear(self):
        self.put("I live in Bursa.");self.m.clear();self.assertEqual(self.m.answer("Where do I live?"),UNKNOWN)
    def test_unhandled_question(self):
        self.put("I live in Bursa.");self.assertEqual(self.m.answer("Where did my friend live?"),UNKNOWN)
if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print(json.dumps(dict(experiment="lena_explicit_fact_memory",tests=result.testsRun,passed=result.wasSuccessful(),release_eligible=False,scope="narrow rule-based English facts, explicit confirmations, authored tests, not independent accuracy")),flush=True)
    raise SystemExit(not result.wasSuccessful())
