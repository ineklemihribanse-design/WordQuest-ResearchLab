"""Research-only device report shape checks. Never certifies product acceptance.
No raw audio, transcripts, serial numbers, user IDs or API keys in reports.
Synthetic fixtures below are unit tests, not device measurements.
"""
import math
import re
import unittest

ROUTES = {'speaker', 'wired', 'bluetooth'}
CASES = {'quiet', 'noise', 'echo', 'double_talk', 'route_change',
         'dropout', 'background_resume', 'offline', 'cancel'}
FIELDS = {'source_sha', 'apk_sha256', 'device_class', 'android_api', 'abi',
          'route', 'cases', 'duration_s', 'barge_ms', 'reply_ms',
          'false_interrupts', 'interrupt_opportunities', 'peak_rss_mib',
          'battery_start_pct', 'battery_end_pct', 'peak_temp_c',
          'crashes', 'stale_playbacks', 'scope'}


def numeric(x, low=0, high=math.inf):
    return type(x) in (int, float) and math.isfinite(x) and low <= x <= high


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def inspect(report):
    """Return completeness and observed threshold checks, not approval."""
    out = {'complete': False, 'accepted': False, 'release_eligible': False}
    if not isinstance(report, dict) or set(report) != FIELDS:
        return dict(out, reason='schema')
    for key, n in [('source_sha', 40), ('apk_sha256', 64)]:
        if not isinstance(report[key], str) or not re.fullmatch('[a-f0-9]{%d}' % n, report[key]):
            return dict(out, reason=key)
    if report['scope'] != 'physical_android_claim_unverified':
        return dict(out, reason='scope')
    if (report['device_class'] not in ('phone', 'tablet') or
        type(report['android_api']) is not int or report['android_api'] < 26 or
        report['abi'] not in ('arm64-v8a', 'x86_64') or report['route'] not in tuple(ROUTES)):
        return dict(out, reason='device_or_route')
    cases = report['cases']
    if not isinstance(cases, list) or not all(isinstance(c, str) for c in cases) or set(cases) != CASES or len(cases) != len(CASES):
        return dict(out, reason='scenario_coverage')
    for key in ('barge_ms', 'reply_ms'):
        v = report[key]
        if not isinstance(v, list) or len(v) < 100 or not all(numeric(x) for x in v):
            return dict(out, reason=key)
    for key in ('false_interrupts', 'interrupt_opportunities', 'crashes', 'stale_playbacks'):
        if type(report[key]) is not int or report[key] < 0:
            return dict(out, reason=key)
    n = report['interrupt_opportunities']
    if n < 100 or report['false_interrupts'] > n:
        return dict(out, reason='interrupt_counts')
    for key, low, high in [('duration_s', 3600, math.inf), ('peak_rss_mib', 1, math.inf),
                           ('battery_start_pct', 0, 100), ('battery_end_pct', 0, 100),
                           ('peak_temp_c', -20, 100)]:
        if not numeric(report[key], low, high):
            return dict(out, reason=key)
    b, r = p95(report['barge_ms']), p95(report['reply_ms'])
    far = report['false_interrupts'] / n
    return dict(out, complete=True, reason='independent_review_required',
                barge_p95_ms=b, reply_p95_ms=r, false_interrupt_rate=far,
                observed_thresholds_met=(b <= 150 and r <= 1000 and far <= .02 and
                                         report['crashes'] == report['stale_playbacks'] == 0))


class Tests(unittest.TestCase):
    def fixture(self):
        return dict(source_sha='a'*40, apk_sha256='b'*64, device_class='phone',
                    android_api=35, abi='arm64-v8a', route='speaker', cases=sorted(CASES),
                    duration_s=3600, barge_ms=[100]*100, reply_ms=[900]*100,
                    false_interrupts=2, interrupt_opportunities=100, peak_rss_mib=400,
                    battery_start_pct=80, battery_end_pct=65, peak_temp_c=38,
                    crashes=0, stale_playbacks=0, scope='physical_android_claim_unverified')

    def check(self, **changes):
        return inspect(dict(self.fixture(), **changes))

    def test_complete_never_approved(self):
        r = self.check()
        self.assertTrue(r['complete'] and r['observed_thresholds_met'])
        self.assertFalse(r['accepted'] or r['release_eligible'])

    def test_missing_scenario(self): self.assertFalse(self.check(cases=['quiet'])['complete'])
    def test_short_session(self): self.assertFalse(self.check(duration_s=3599)['complete'])
    def test_short_sample(self): self.assertFalse(self.check(barge_ms=[1])['complete'])
    def test_bad_hash(self): self.assertFalse(self.check(apk_sha256='x')['complete'])
    def test_nan(self): self.assertFalse(self.check(reply_ms=[float('nan')]*100)['complete'])
    def test_false_interrupts(self): self.assertFalse(self.check(false_interrupts=3)['observed_thresholds_met'])
    def test_stale(self): self.assertFalse(self.check(stale_playbacks=1)['observed_thresholds_met'])
    def test_barge(self): self.assertFalse(self.check(barge_ms=[151]*100)['observed_thresholds_met'])
    def test_reply(self): self.assertFalse(self.check(reply_ms=[1001]*100)['observed_thresholds_met'])
    def test_p95(self): self.assertEqual(p95([100]*95+[1000]*5), 100)
    def test_extra_private_field(self): self.assertFalse(self.check(transcript='synthetic')['complete'])
    def test_scope(self): self.assertFalse(self.check(scope='linux')['complete'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
