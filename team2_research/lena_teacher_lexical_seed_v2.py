"""Original, deterministic teacher seed bank; split by lexical item before expansion.
Not expert-graded, not free-form dialogue; no real learner data."""
import hashlib,json,re
LEVELS=('A1','A2','B1','B2','C1','C2','YDS')
BANK={
 'past': 'go:went;eat:ate;drink:drank;see:saw;take:took;give:gave;write:wrote;read:read;buy:bought;think:thought;teach:taught;catch:caught;bring:brought;find:found;make:made;come:came;run:ran;swim:swam;sing:sang;sleep:slept;drive:drove;break:broke;choose:chose;speak:spoke',
 'plural': 'child:children;mouse:mice;person:people;tooth:teeth;foot:feet;goose:geese;woman:women;man:men;ox:oxen;leaf:leaves;knife:knives;wolf:wolves;box:boxes;city:cities;baby:babies;church:churches;bus:buses;dish:dishes;wish:wishes;story:stories',
 'opposite': 'hot:cold;early:late;empty:full;light:dark;young:old;fast:slow;easy:difficult;noisy:quiet;clean:dirty;thick:thin;wide:narrow;strong:weak;safe:dangerous;cheap:expensive;deep:shallow;near:far;wet:dry;rich:poor;smooth:rough;soft:hard',
 'comparative': 'tall:taller;short:shorter;small:smaller;long:longer;big:bigger;thin:thinner;happy:happier;easy:easier;heavy:heavier;good:better;bad:worse;old:older;young:younger;wide:wider;large:larger;nice:nicer;late:later;early:earlier;hot:hotter;cold:colder',
 'meaning': 'enormous:very large;exhausted:very tired;purchase:to buy;reliable:able to be trusted;rarely:not often;tiny:very small;ancient:very old;rapid:very fast;silent:without sound;fragile:easily broken;generous:willing to give;honest:truthful;brief:short in duration;vacant:unoccupied;assist:to help;depart:to leave;arrive:to reach a place;select:to choose;repair:to fix;observe:to watch carefully;avoid:to stay away from;reduce:to make smaller;increase:to make larger;require:to need'
}
TEMPLATES={
 'past':('What is the past tense of {w}?','Give the simple past form of {w}.','How do I say {w} in the simple past?','Which form of {w} is used for the simple past?'),
 'plural':('What is the plural of {w}?','Give the plural form of {w}.','How do I make {w} plural?','Which plural form should I use for {w}?'),
 'opposite':('What is an opposite of {w}?','Give an antonym of {w}.','Which word means the opposite of {w}?','Tell me a word with the opposite meaning of {w}.'),
 'comparative':('What is the comparative form of {w}?','Give the comparative of {w}.','How do I compare things using {w}?','Which comparative form should I use for {w}?'),
 'meaning':('What does {w} mean?','Explain the meaning of {w}.','Give a short definition of {w}.','How would you define {w}?')
}
def corpus():
    rows={k:[] for k in ('fit','cal','dev')}
    concepts={k:set() for k in rows}
    for family,items in BANK.items():
        for item in items.split(';'):
            w,a=item.split(':',1)
            # Same lexical item, including different tasks, always in same split.
            h=int(hashlib.sha256(('wq-lexical-v1:'+w).encode()).hexdigest()[:8],16)%10
            split='fit' if h<7 else ('cal' if h<8 else 'dev')
            concepts[split].add(w)
            for level in LEVELS:
                for i,t in enumerate(TEMPLATES[family]):
                    q=t.format(w=w)
                    answer=(f'The answer is {a}.' if family!='meaning' else f'{w.capitalize()} means {a}.')
                    rows[split].append(dict(level=level,family=family,word=w,expected=a,question=q,answer=answer,template=i))
    assert not concepts['fit']&concepts['cal'] and not concepts['fit']&concepts['dev'] and not concepts['cal']&concepts['dev']
    assert len({(r['level'],r['question']) for rs in rows.values() for r in rs})==sum(map(len,rows.values()))
    return rows
def prompt(r):
    return f"English tutor, level {r['level']}. Give a short direct answer.\nStudent: {r['question']}\nTutor:"
def hit(r,reply):
    return bool(re.search(r'\b'+re.escape(r['expected'])+r'\b',reply,re.I))
if __name__=='__main__':
    data=corpus()
    print(json.dumps(dict(event='teacher_lexical_seed_v2',records={k:len(v) for k,v in data.items()},distinct_questions={k:len({r['question'] for r in v}) for k,v in data.items()},lexical_items={k:len({r['word'] for r in v}) for k,v in data.items()},scope='authored narrow lexical facts, level labels and paraphrases; not CEFR certification or independent dialogues',release_eligible=False)),flush=True)
