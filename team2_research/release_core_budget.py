"""Fixed APK budget planner: measured inventory, no model removal or builds.
All scenarios are estimates from the verified archive, not actual APK sizes.
"""
import json,unittest
APK=715372740
GROUPS={'lena':367240566,'moonshine':123750756,'phoneme':121927257,'x86_64':46426208,'arm64':40791504}
KOKORO_FP32=325560556
KOKORO_INT8=114203756
MOON_MODELS=123967539
ZIPFORMER=72654782
MIB=1048576
def plan():
    arm=APK-GROUPS['x86_64']
    core=arm-sum(GROUPS[n] for n in ('lena','moonshine','phoneme'))
    savings=(KOKORO_FP32-KOKORO_INT8)+(MOON_MODELS-ZIPFORMER)
    return {
        'source_apk_sha256':'66dee1174a2107e52698aef1cad2513aa81d942b688dc680a74ba926ec649cce',
        'source_audit_run':48634885550,
        'original_bytes':APK,
        'profiles':{
            'arm64_full_fp32':arm,
            'arm64_full_int8_zipformer_estimate':arm-savings,
            'arm64_core_optional_models':core,
            'arm64_core_plus_zipformer_estimate':core+ZIPFORMER,
        },
        'optional_payloads':{
            'lena_fp32_measured':GROUPS['lena'],
            'lena_int8_estimated':GROUPS['lena']-(KOKORO_FP32-KOKORO_INT8),
            'asr_moonshine_measured':GROUPS['moonshine'],
            'asr_zipformer_raw_models_only':ZIPFORMER,
            'phoneme_measured':GROUPS['phoneme'],
        },
        'core_budget_bytes':100*MIB,
        'core_budget_estimate_pass':core<=100*MIB,
        'capability_policy':{
            'missing_lena':'show unavailable or explicitly use platform TTS; never claim custom voice',
            'missing_asr':'show unavailable or explicitly use platform ASR; no fabricated transcript',
            'missing_phoneme':'no phone diagnosis; retain recording only',
            'missing_grammar':'no automatic correction; portable research detector is not correction',
            'invalid_pack':'reject and preserve previously active model',
        },
        'release_eligible':False,
        'scope':'measured compressed entry subtraction; new ZIP alignment, assets, installed size, runtime RAM and real APK sizes are unverified; optional packages require separate rights and device acceptance',
    }
class Tests(unittest.TestCase):
    def test_exact_core(self):self.assertEqual(plan()['profiles']['arm64_core_optional_models'],56027953)
    def test_core_budget(self):self.assertTrue(plan()['core_budget_estimate_pass'])
    def test_no_release(self):self.assertFalse(plan()['release_eligible'])
    def test_no_double_count(self):
        p=plan();self.assertEqual(p['profiles']['arm64_core_optional_models']+sum(GROUPS[n] for n in ('lena','moonshine','phoneme','x86_64')),APK)
    def test_asr_optional(self):
        p=plan()['profiles'];self.assertEqual(p['arm64_core_plus_zipformer_estimate']-p['arm64_core_optional_models'],ZIPFORMER)
if __name__=='__main__':
    if not unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():raise SystemExit(1)
    print(json.dumps(plan(),indent=2))
