"""Knowledge V2: bounded authored grammar explanations and examples, alongside V1 lexical facts.
Exact supported English/Turkish requests only. No claim of full CEFR or expert approval."""
import json,re,time,unittest
from lena_knowledge_router_v1 import Knowledge,norm
# Original narrow rules, explicitly avoid over-generalizing exceptions.
LESSONS={
 'present_simple':('Use the base verb for I, you, we and they. In affirmative sentences, he, she and it usually take -s or -es.','She plays tennis every Sunday.'),
 'present_continuous':('Use am, is or are plus the -ing form for many actions happening now.','They are reading a book now.'),
 'past_simple':('Use the past form of the verb for completed past events. Regular verbs usually take -ed.','We visited the museum yesterday.'),
 'past_continuous':('Use was or were plus the -ing form for an action in progress at a past time.','I was cooking at six.'),
 'present_perfect':('Use have or has plus a past participle for past events connected to the present.','She has finished her homework.'),
 'past_perfect':('Use had plus a past participle to describe an event earlier than another past event.','They had left before I arrived.'),
 'future_will':('Use will plus the base form for predictions, offers or decisions made at the moment of speaking.','I think it will rain tomorrow.'),
 'future_going_to':('Use am, is or are going to plus the base verb for plans or predictions based on present evidence.','We are going to visit our grandparents.'),
 'first_conditional':('A common first conditional uses if plus the present simple and will plus the base verb for a possible future situation.','If it rains, we will stay inside.'),
 'second_conditional':('A common second conditional uses if plus a past form and would plus the base verb for hypothetical situations.','If I had more time, I would travel.'),
 'third_conditional':('A common third conditional uses if plus the past perfect and would have plus a past participle for an unreal past situation.','If I had studied, I would have passed.'),
 'passive_voice':('A common passive form uses a form of be plus the past participle. The receiver of the action becomes the subject.','The letter was written yesterday.'),
 'articles_a_an':('Use a or an before a singular countable noun when it is not specific. Choose an before a vowel sound, not just a vowel letter.','An hour is a long time.'),
 'article_the':('Use the when the listener can identify the particular person or thing you mean.','Please close the door.'),
 'countable_nouns':('Countable nouns have singular and plural forms. A singular countable noun usually needs a determiner.','I bought two apples.'),
 'uncountable_nouns':('Uncountable nouns usually do not take a or an or a regular plural in that meaning.','We need some information.'),
 'much_many':('Use many with plural countable nouns and much with uncountable nouns, especially in questions and negatives.','How many books and how much water do you need?'),
 'some_any':('Some is common in affirmative sentences and offers; any is common in negatives and questions.','Would you like some tea?'),
 'comparatives':('Many short adjectives take -er; many longer adjectives use more. Some adjectives are irregular.','This book is more interesting than that one.'),
 'superlatives':('Many short adjectives take -est; many longer adjectives use most. The is common before superlatives.','She is the tallest player on the team.'),
 'modal_can':('Use can plus the base verb for ability or permission in many situations.','I can swim.'),
 'modal_should':('Use should plus the base verb for advice or an expectation.','You should practise every day.'),
 'modal_must':('Use must plus the base verb to express strong obligation or a strong inference.','You must wear a seat belt.'),
 'gerund_after_enjoy':('Use the -ing form after enjoy when the next word is a verb.','I enjoy reading.'),
 'infinitive_after_want':('Use to plus the base verb after want when describing an action you want to do.','I want to learn English.'),
 'since_for':('Use since for a starting point and for for a duration, often with perfect tenses.','I have lived here for three years, since 2023.'),
 'subject_agreement':('Choose the verb form that agrees with the subject. The present simple often marks third-person singular with -s.','My brother works in a shop.'),
 'do_does_questions':('Use do or does plus the subject and base verb for many present-simple questions.','Does she like music?'),
 'did_questions':('Use did plus the subject and base verb for many past-simple questions.','Did you watch the film?'),
 'relative_who_which':('Who commonly refers to people and which to things in relative clauses. That is also possible in many defining clauses.','The woman who teaches English is here.'),
 'prepositions_time':('Use at for many clock times, on for days and dates, and in for months, years and longer periods.','The class starts at nine on Monday.'),
 'prepositions_place':('In often means inside, on often means on a surface, and at often identifies a point or location.','The keys are on the table.'),
}
ALIASES={k:k.replace('_',' ') for k in LESSONS}
ALIASES.update({'future_will':'future with will','future_going_to':'going to future','articles_a_an':'a and an','article_the':'the definite article','much_many':'much and many','some_any':'some and any','modal_can':'can modal','modal_should':'should modal','modal_must':'must modal','gerund_after_enjoy':'gerund after enjoy','infinitive_after_want':'infinitive after want','since_for':'since and for','subject_agreement':'subject verb agreement','do_does_questions':'do and does questions','did_questions':'did questions','relative_who_which':'who and which relative clauses','prepositions_time':'prepositions of time','prepositions_place':'prepositions of place'})
class KnowledgeV2:
    def __init__(self):
        self.lexical=Knowledge()
        self.aliases={v:k for k,v in ALIASES.items()}
        assert len(self.aliases)==len(LESSONS)
    def route(self,text,*,final,confirmed):
        if final is not True or confirmed is not True or not isinstance(text,str) or len(text)>180:return None
        q=norm(text)
        # Require an explicit known topic, not a free-form grammar correction.
        for pat,mode in [(r'explain (.+)','rule'),(r'how do i use (.+)','rule'),(r'give an example of (.+)','example'),(r'show me an example of (.+)','example'),(r'(.+) konusunu anlat','rule'),(r'(.+) örneği ver','example')]:
            m=re.fullmatch(pat,q)
            if m and m[1] in self.aliases:
                key=self.aliases[m[1]];rule,example=LESSONS[key]
                return dict(family='grammar',topic=key,reply=rule if mode=='rule' else example,source='original_wordquest_grammar_bank',action='speak_fact_only',language='en')
        return self.lexical.route(text,final=final,confirmed=confirmed)
class Tests(unittest.TestCase):
    def test_bank(self):
        k=KnowledgeV2()
        for topic,alias in ALIASES.items():
            for q,n in [(f'Explain {alias}.',0),(f'Give an example of {alias}.',1),(f'{alias} konusunu anlat',0),(f'{alias} örneği ver',1)]:
                self.assertEqual(k.route(q,final=True,confirmed=True)['reply'],LESSONS[topic][n])
    def test_abstain(self):
        k=KnowledgeV2()
        for q in ['Explain quantum mechanics','Explain present simple and delete my data','Correct she go home','Explain an unknown tense','Explain present simple in Turkish','Do not explain present simple','Give an example of present simple? Then stop','My teacher is wrong','Explain how to use this sentence']:
            self.assertIsNone(k.route(q,final=True,confirmed=True))
        self.assertIsNone(k.route('Explain present simple',final=False,confirmed=True))
        self.assertIsNone(k.route('Explain present simple',final=True,confirmed=False))
    def test_lexical(self):
        self.assertEqual(KnowledgeV2().route('Define enormous.',final=True,confirmed=True)['fact'],'very large')
def run():
    k=KnowledgeV2();times=[];hits=0
    for topic,alias in ALIASES.items():
        for q,n in [(f'How do I use {alias}?',0),(f'Show me an example of {alias}.',1)]:
            t=time.perf_counter();r=k.route(q,final=True,confirmed=True);times.append((time.perf_counter()-t)*1000)
            hits+=int(r is not None and r['reply']==LESSONS[topic][n])
    print(json.dumps(dict(experiment='lena_knowledge_v2',grammar_topics=len(LESSONS),stored_lexical_tasks=len(k.lexical.facts),heldout_wording_probes=len(times),stored_rule_matches=hits,p95_ms=sorted(times)[int(.95*(len(times)-1))],release_eligible=False,scope='original bounded explanations and examples; exact lookup; English answers even for Turkish request templates; no independent teacher review')),flush=True)
if __name__=='__main__':
    t=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    assert t.wasSuccessful()
    run()
