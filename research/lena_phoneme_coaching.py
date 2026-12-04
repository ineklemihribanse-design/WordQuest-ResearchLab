"""Offline Turkish coaching text, separate from acoustic diagnosis.
Only consume an approved decision from a validated upstream engine.
No model scores are computed here. Never infer a phone from spelling.
Research prototype; not integrated into Android.
"""
import json
import unittest

# Expected sound -> concise Turkish instruction. IPA labels describe
# broad pedagogical targets, not an exhaustive inventory of accent variants.
CUES = {
    "i":"Dili öne ve yukarı kaldır; dudaklarını hafifçe yay.",
    "ɪ":"Dili öne yakın tut ama /i/ sesine göre biraz gevşet.",
    "ɛ":"Dili önde tut, ağzını orta genişlikte aç.",
    "æ":"Dili önde ve alçakta tut; çeneni /ɛ/ sesinden daha çok aç.",
    "ɑ":"Çeneni aç, dili arkaya yakın ve alçakta tut.",
    "ɒ":"Çeneni aç, dili arkada tut ve dudaklarını hafif yuvarla.",
    "ɔ":"Dili arkada, orta açıklıkta tut; dudaklarını yuvarla.",
    "ʊ":"Dili arkaya yakın ve yukarıda, dudaklarını gevşek ve yuvarlak tut.",
    "u":"Dili yukarı kaldır, dudaklarını yuvarla.",
    "ʌ":"Çeneni hafif aç, dili merkezde veya merkeze yakın tut.",
    "ə":"Vurgusuz hecede dili ve çeneyi gevşet; kısa ve doğal söyle.",
    "ɜ":"Dili merkezde, orta açıklıkta tut.",
    "ɝ":"Dili merkezde tut; Amerikan İngilizcesindeki r rengini koru.",
    "ɚ":"Vurgusuz merkezî sesi hafif r rengiyle söyle.",
    "eɪ":"Öndeki e benzeri sesten /ɪ/ yönüne kay.",
    "aɪ":"Açık a benzeri sesten /ɪ/ yönüne kay.",
    "ɔɪ":"Yuvarlak o benzeri sesten /ɪ/ yönüne kay.",
    "aʊ":"Açık a benzeri sesten /ʊ/ yönüne kay.",
    "oʊ":"O benzeri sesten /ʊ/ yönüne doğal bir geçiş yap.",
    "əʊ":"Merkezî bir sesten /ʊ/ yönüne doğal bir geçiş yap.",
    "ɪə":"Öndeki /ɪ/ sesinden gevşek merkezî sese geç.",
    "eə":"Öndeki e benzeri sesten merkezî sese geç.",
    "ʊə":"Yuvarlak /ʊ/ sesinden gevşek merkezî sese geç.",
    "p":"Dudaklarını kapatıp havayı kısa bir patlamayla bırak; ses tellerini titreştirme.",
    "b":"Dudaklarını kapatıp aç; sesli b niteliğini koru.",
    "t":"Dil ucunu üst dişlerin arkasındaki diş etine değdirip bırak.",
    "d":"Dil ucunu üst dişlerin arkasındaki diş etine değdirip sesli biçimde bırak.",
    "k":"Dilin arkasını yumuşak damağa değdirip havayı bırak.",
    "ɡ":"Dilin arkasını yumuşak damağa değdir; sesli g niteliğini koru.",
    "f":"Üst dişlerini alt dudağa hafifçe değdir, titreşimsiz hava ver.",
    "v":"Üst dişlerini alt dudağa hafifçe değdir, ses tellerini titreştir.",
    "θ":"Dil ucunu dişlerinin arasına hafifçe yaklaştır; havayı kesmeden geçir.",
    "ð":"Dil ucunu dişlerine hafifçe yaklaştır; hava geçirirken ses tellerini titreştir.",
    "s":"Dil ucunu diş etine yaklaştır; dar aralıktan titreşimsiz hava geçir.",
    "z":"Dil ucunu diş etine yaklaştır; hava geçirirken ses tellerini titreştir.",
    "ʃ":"Dili diş etinin biraz arkasına yaklaştır; kesintisiz hava geçir.",
    "ʒ":"Dili diş etinin biraz arkasına yaklaştır; ses tellerini titreştirerek hava geçir.",
    "tʃ":"Önce havayı kısa süre kapat, ardından ş benzeri sürtünmeyle bırak.",
    "dʒ":"Önce havayı kısa süre kapat, ardından sesli j benzeri sürtünmeyle bırak.",
    "h":"Boğazı sıkmadan nefesi geçir.",
    "m":"Dudakları kapat; sesi burundan çıkar.",
    "n":"Dil ucunu diş etine değdir; sesi burundan çıkar.",
    "ŋ":"Dilin arkasını yumuşak damağa değdir; sesi burundan çıkar.",
    "l":"Dil ucunu diş etine değdir; havanın dilin yanlarından geçmesine izin ver.",
    "ɹ":"Dil ucunu damağa değdirmeden r biçimini oluştur; Türkçedeki gibi vurma.",
    "j":"Dilin önünü damağa yaklaştır ve bir sonraki ünlüye kay.",
    "w":"Dudaklarını yuvarla, dişlerini dudağa değdirmeden sonraki ünlüye geç.",
}
ALIASES={"g":"ɡ","r":"ɹ","ʧ":"tʃ","ʤ":"dʒ","iː":"i","uː":"u","ɔː":"ɔ","ɑː":"ɑ","ɜː":"ɜ"}
PAIR_CUES={
    ("θ","t"):"Dilini kapatıp patlatma; dişlerin arasından kesintisiz hava geçir.",
    ("t","θ"):"Dil ucunu diş etine değdir; havayı kısa süre kapatıp bırak.",
    ("ð","d"):"Dili diş etine bastırma; dişlerine yaklaştırıp sesli hava geçir.",
    ("ɪ","i"):"Dili /i/ kadar yukarı kaldırma; gevşek ve daha açık tut.",
    ("i","ɪ"):"Dili daha yukarı ve öne kaldır; dudaklarını hafifçe yay.",
    ("æ","ɛ"):"Çeneni /ɛ/ sesinden daha çok aç; dili önde tut.",
    ("ɛ","æ"):"Çeneni biraz daha kapat; dili önde tut.",
    ("w","v"):"Üst dişleri dudağa değdirme; dudaklarını yuvarlayıp ünlüye geç.",
    ("v","w"):"Üst dişleri alt dudağa hafifçe değdir ve sesi titreştir.",
    ("ɹ","l"):"Dil ucunu damağa değdirme; İngilizce r biçimini koru.",
    ("l","ɹ"):"Dil ucunu diş etine değdir ve havayı yanlardan geçir.",
    ("ʊ","u"):"Dili biraz gevşet; dudaklarını daha az sıkı yuvarla.",
    ("u","ʊ"):"Dili biraz daha yukarı kaldır ve dudaklarını yuvarla.",
    ("ʃ","tʃ"):"Başta patlama yapma; ş sesinde hava kesintisiz aksın.",
    ("tʃ","ʃ"):"Başta havayı kısa süre kapat, sonra sürtünmeyle bırak.",
}
# Regionally acceptable variation is not itself an error. The upstream
# adjudicator must resolve context; this layer must not overrule it.
VARIANT_RISK={frozenset(p) for p in [
    ("ɑ","ɔ"),("ɑ","ɒ"),("ɔ","ɒ"),("oʊ","əʊ"),("ɝ","ɜ"),("ɚ","ə"),("t","ɾ")
]}
def normalize(p):
    return ALIASES.get(p,p) if isinstance(p,str) else None

def coach(decision):
    """Convert a validated contract decision to one Turkish coaching message.
    The caller must enforce authentic upstream evidence; this is not an auth boundary.
    """
    neutral={"action":"abstain","message":None,"penalty":0}
    if not isinstance(decision,dict):return neutral
    action=decision.get("action")
    if action=="repeat_recording":
        return dict(action=action,message="Kaydı daha sessiz bir ortamda tekrar alalım.",penalty=0)
    word=decision.get("word")
    if not isinstance(word,str) or not word.strip() or len(word)>100 or any(ord(c)<32 for c in word):return neutral
    if action=="neutral_word_retry":
        return dict(action=action,message=f"«{word}» kelimesini bir kez daha doğal biçimde söyle.",penalty=0)
    if action!="specific_correction" or decision.get("validated_upstream") is not True or decision.get("acceptable_variant") is not False:return neutral
    expected=normalize(decision.get("expected"));observed=normalize(decision.get("observed"))
    if expected not in CUES or observed not in CUES or expected==observed:return neutral
    if frozenset((expected,observed)) in VARIANT_RISK:
        return dict(action="neutral_word_retry",message=f"«{word}» kelimesini bir kez daha doğal biçimde söyle.",penalty=0)
    cue=PAIR_CUES.get((expected,observed),CUES[expected])
    return dict(action=action,word=word,expected=expected,observed=observed,
                message=cue,penalty=0)

class Tests(unittest.TestCase):
    def setUp(self):
        self.d=dict(action="specific_correction",word="three",expected="θ",observed="t",
                    validated_upstream=True,acceptable_variant=False)
    def test_exact_cue(self):
        self.assertIn("kesintisiz",coach(self.d)["message"])
    def test_unvalidated(self):
        self.assertEqual(coach(dict(self.d,validated_upstream=False))["action"],"abstain")
    def test_acceptable_variant(self):
        self.assertEqual(coach(dict(self.d,acceptable_variant=True))["action"],"abstain")
    def test_unknown(self):
        self.assertEqual(coach(dict(self.d,expected="unknown"))["action"],"abstain")
    def test_alias(self):
        self.assertEqual(coach(dict(self.d,expected="iː",observed="ɪ"))["expected"],"i")
    def test_alias_same(self):
        self.assertEqual(coach(dict(self.d,expected="iː",observed="i"))["action"],"abstain")
    def test_variant_risk(self):
        self.assertEqual(coach(dict(self.d,expected="oʊ",observed="əʊ"))["action"],"neutral_word_retry")
    def test_retry(self):
        a=coach(dict(action="neutral_word_retry",word="three"))
        self.assertEqual(a["penalty"],0);self.assertNotIn("observed",a)
    def test_audio(self):
        self.assertEqual(coach(dict(action="repeat_recording"))["action"],"repeat_recording")
    def test_unsupported_edit(self):
        self.assertEqual(coach(dict(self.d,action="deletion"))["action"],"abstain")
    def test_inventory(self):
        self.assertTrue(all(a in CUES and b in CUES for a,b in PAIR_CUES))
        self.assertTrue(all(v in CUES for v in ALIASES.values()))
    def test_no_spelling_inference(self):
        self.assertEqual(coach(dict(action="specific_correction",word="three"))["action"],"abstain")

if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print("LENA_COACHING",json.dumps(dict(tests=result.testsRun,passed=result.wasSuccessful(),
          cue_symbols=len(CUES),directed_pair_cues=len(PAIR_CUES),acoustic_accuracy_measured=False,
          release_approved=False)),flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
