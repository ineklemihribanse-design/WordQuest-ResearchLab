"""Additional authored lexical items; preserve V2 lexical groups, make a new
unseen-word test. These are template records, not human-rated dialogues."""
from lena_teacher_lexical_seed_v2 import BANK,TEMPLATES,LEVELS,corpus as original
import hashlib,json
EXTRA={
'past':'begin:began;become:became;bid:bid;bite:bit;blow:blew;build:built;deal:dealt;dig:dug;draw:drew;dream:dreamed;fall:fell;feed:fed;feel:felt;fight:fought;fly:flew;forget:forgot;forgive:forgave;freeze:froze;grow:grew;hang:hung;hear:heard;hide:hid;hit:hit;hold:held;hurt:hurt;keep:kept;know:knew;lay:laid;lead:led;leave:left;lend: lent;let:let;lose:lost;mean:meant;meet:met;pay:paid;put:put;ride:rode;ring:rang;rise:rose;say:said;seek:sought;sell:sold;send:sent;set:set;shake:shook;shine:shone;shoot:shot;show:showed;shut:shut;sit:sat;slide:slid;smell:smelled;spend:spent;stand:stood;steal:stole;stick:stuck;strike:struck;sweep:swept;tear:tore;tell:told;throw:threw;understand:understood;wake:woke;wear:wore;win:won',
'plural':'calf:calves;shelf:shelves;thief:thieves;loaf:loaves;half:halves;life:lives;wife:wives;potato:potatoes;tomato:tomatoes;hero:heroes;echo:echoes;quiz:quizzes;class:classes;glass:glasses;brush:brushes;fox:foxes;watch:watches;bench:benches;match:matches;peach:peaches;lady:ladies;party:parties;country:countries;family:families;library:libraries;cherry:cherries;berry:berries;puppy:puppies;butterfly:butterflies;fly:flies;monkey:monkeys;key:keys;toy:toys;boy:boys;day:days;valley:valleys;deer:deer;sheep:sheep;species:species;series:series',
'opposite':'awake:asleep;alive:dead;open:closed;wet:dry;rough:smooth;bright:dim;hard:soft;loose:tight;inside:outside;above:below;left:right;up:down;front:back;push:pull;enter:exit;accept:reject;include:exclude;increase:decrease;arrival:departure;victory:defeat;success:failure;maximum:minimum;public:private;temporary:permanent;natural:artificial;possible:impossible;visible:invisible;legal:illegal;patient:impatient;polite:impolite;regular:irregular;honest:dishonest;kind:unkind;usual:unusual;certain:uncertain;fair:unfair;correct:incorrect;complete:incomplete;active:inactive;direct:indirect',
'comparative':'smart:smarter;slow:slower;quick:quicker;bright:brighter;dark:darker;clean:cleaner;dirty:dirtier;pretty:prettier;funny:funnier;busy:busier;lazy:lazier;healthy:healthier;wealthy:wealthier;friendly:friendlier;strong:stronger;weak:weaker;deep:deeper;shallow:shallower;cheap:cheaper;rich:richer;poor:poorer;thick:thicker;warm:warmer;cool:cooler;dry:drier;wet:wetter;flat:flatter;sad:sadder;fat:fatter;red:redder;fit:fitter;safe:safer;brave:braver;wise:wiser;fine:finer;near:nearer;clear:clearer;quiet:quieter;noisy:noisier;sharp:sharper',
'meaning':'accurate:correct and precise;annual:happening every year;approximate:nearly exact;beneficial:helpful;calculate:to work out;capable:able to do something;combine:to join together;commence:to begin;confirm:to verify;construct:to build;consume:to use up;contribute:to give something;decline:to decrease;defend:to protect;demonstrate:to show;detect:to discover;diminish:to become smaller;distribute:to give out;efficient:working without waste;emerge:to come out;enable:to make possible;enhance:to improve;essential:absolutely necessary;evaluate:to assess;evident:clear to see;expand:to grow larger;explain:to make clear;explicit:clearly stated;facilitate:to make easier;familiar:well known;frequent:happening often;fundamental:basic and important;generate:to produce;gradual:happening slowly;identify:to recognize;illustrate:to explain with examples;immediate:happening at once;imply:to suggest indirectly;indicate:to point out;initial:happening at the beginning;inspect:to examine closely;integrate:to combine into a whole;interpret:to explain the meaning;investigate:to examine carefully;maintain:to keep in good condition;modify:to change;notable:worthy of attention;obtain:to get;omit:to leave out;permit:to allow;persuade:to convince;prevent:to stop from happening;prior:earlier;prohibit:to forbid;promote:to encourage;propose:to suggest;retain:to keep;reveal:to make known;significant:important;sufficient:enough;subsequent:coming after;transfer:to move;ultimate:final;utilize:to use;vary:to differ'
}
def corpus():
    old=original()
    rows={k:list(old[k]) for k in old};rows['fresh']=[]
    old_words={r['word'] for rs in old.values() for r in rs}
    old_pairs={(r['family'],r['word']) for rs in old.values() for r in rs}
    seen=set()
    for family,items in EXTRA.items():
        for item in items.split(';'):
            w,a=(x.strip() for x in item.split(':',1))
            if w in old_words or (family,w) in seen:continue
            seen.add((family,w))
            h=int(hashlib.sha256(('wq-new-lexical-v3:'+w).encode()).hexdigest()[:8],16)%10
            split='fit' if h<8 else 'fresh'
            for level in LEVELS:
                for i,t in enumerate(TEMPLATES[family]):
                    q=t.format(w=w)
                    answer=f'The answer is {a}.' if family!='meaning' else f'{w.capitalize()} means {a}.'
                    rows[split].append(dict(level=level,family=family,word=w,expected=a,question=q,answer=answer,template=i))
    keys={k:{r['word'] for r in v} for k,v in rows.items()}
    for k in keys:
        for j in keys:
            if k!=j:assert not keys[k]&keys[j],(k,j)
    for rs in rows.values():
        assert len({(r['level'],r['question']) for r in rs})==len(rs)
    return rows
def selected(rows):
    # fixed per-split independent RNG, one question per lexical task in each heldout set
    import numpy as np
    out={}
    for split,limit,seed in [('fit',768,762),('cal',36,763),('dev',48,764),('fresh',64,765)]:
        rng=np.random.default_rng(seed);seen=set();z=[]
        for i in rng.permutation(len(rows[split])):
            r=rows[split][i];k=(r['family'],r['word'])
            if split!='fit' and k in seen:continue
            z.append(r);seen.add(k)
            if len(z)==limit:break
        out[split]=z
    assert len(out['fit'])==768 and len(out['fresh'])>=24
    return out
if __name__=='__main__':
    data=corpus()
    print(json.dumps(dict(event='teacher_lexical_seed_v3',records={k:len(v) for k,v in data.items()},questions={k:len({r['question'] for r in v}) for k,v in data.items()},words={k:len({r['word'] for r in v}) for k,v in data.items()},selected={k:len(v) for k,v in selected(data).items()},scope='narrow authored lexical seed, not independent dialogues or CEFR certification',release_eligible=False)),flush=True)
