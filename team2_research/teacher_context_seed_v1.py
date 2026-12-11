"""Original synthetic teacher dialogue seed. Held out topic groups before
expansion; explicit missing facts and corrected facts; no real learner data.
Not human-rated, no claim of CEFR certification."""
import hashlib,json,re
TOPICS={
'fit':[
 ('cafe','tea','coffee'),('library','history','science'),('airport','Rome','Paris'),('garden','roses','tulips'),
 ('market','apples','pears'),('museum','paintings','sculptures'),('school','math','English'),('gym','running','cycling'),
 ('hotel','a single room','a double room'),('bakery','bread','cake'),('park','a picnic','a walk'),('cinema','a comedy','a drama'),
 ('station','a train','a bus'),('shop','a jacket','a coat'),('beach','swimming','reading'),('farm','horses','goats'),
 ('office','a meeting','a workshop'),('restaurant','soup','salad'),('clinic','Monday','Friday'),('concert','jazz','classical music')],
'cal':[('pool','diving','water polo'),('bookstore','poetry','fiction'),('theatre','Tuesday','Thursday'),('camp','hiking','fishing')],
'fresh':[('studio','drawing','photography'),('zoo','lions','elephants'),('harbor','sailing','rowing'),('gallery','modern art','portraits'),('college','biology','chemistry'),('festival','folk music','rock music')]
}
def corpus():
    data={}
    for split,topics in TOPICS.items():
        out=[]
        for place,a,b in topics:
            for level in ('A1','A2','B1','B2'):
                for kind,history,q,answer,expect in [
                 ('recall',f'At the {place}, I chose {a}.',f'What did I choose at the {place}?',f'You chose {a}.',a),
                 ('update',f'At the {place}, I first chose {a}. Actually, I chose {b}.',f'What was my final choice at the {place}?',f'You chose {b}.',b),
                 ('unknown',f'I visited the {place}.',f'What time did I arrive at the {place}?','I do not know. You did not tell me the time.','do not know'),
                 ('support',f'I am practising English for a visit to the {place}.','I made a mistake. Can I try again?','Of course. Try again.','try again'),
                 ('roleplay',f'We are practising a conversation at the {place}.','Ask where I want to go.','Where would you like to go?','where'),
                 ('clarification',f'I am talking about the {place}.','It was nice.','What did you enjoy about it?','what')]:
                    # Keep one phrasing per topic/level; explicitly separate
                    # known and missing information, no hidden answer.
                    question=history+'\nStudent: '+q
                    out.append(dict(level=level,family=kind,word=place,question=question,answer=answer,expected=expect))
        data[split]=out
    assert len({x[0] for rs in TOPICS.values() for x in rs})==sum(map(len,TOPICS.values()))
    assert len({(r['level'],r['question']) for rs in data.values() for r in rs})==sum(map(len,data.values()))
    return data
if __name__=='__main__':
    from traininglab_checkpoint_v1 import corpus_digest
    d=corpus()
    print(json.dumps(dict(experiment='teacher_context_seed_v1',counts={k:len(v) for k,v in d.items()},groups={k:len(v) for k,v in TOPICS.items()},digest=corpus_digest(d),scope='authored templates, topic-disjoint; not real learner, human-rated or full CEFR dataset',release_eligible=False)),flush=True)
