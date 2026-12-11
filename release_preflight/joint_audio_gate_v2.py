"""Research-only PCM quality gate; no model, diagnosis or release approval.
Thresholds are provisional and must be calibrated on independent learner audio.
Run directly for deterministic synthetic regression tests.
"""
import math
import struct
import unittest


def assess(pcm, vad_scores):
    """Return an input-routing decision, never a pronunciation verdict."""
    if not isinstance(pcm, bytes) or not pcm or len(pcm) % 640 or len(pcm) > 960000:
        return 'retry_audio', 'format'
    try:
        scores = list(vad_scores)
        if not scores or len(scores) != (len(pcm)//2 + 511)//512:
            return 'retry_audio', 'vad_length'
        if any(isinstance(s, bool) or not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
            return 'retry_audio', 'vad_invalid'
    except (TypeError, ValueError, OverflowError):
        return 'retry_audio', 'vad_invalid'
    samples = [v[0] for v in struct.iter_unpack('<h', pcm)]
    n = len(samples)
    mean = sum(samples)/n
    rms = math.sqrt(sum(v*v for v in samples)/n)
    ac_rms = math.sqrt(sum((v-mean)**2 for v in samples)/n)
    clip = sum(abs(v) >= 32760 for v in samples)/n
    if clip >= .01:
        return 'retry_audio', 'clipping'
    if rms < 100 or ac_rms < 100:
        return 'retry_audio', 'low_ac_energy'
    if abs(mean) > 0.5*rms:
        return 'retry_audio', 'dc_offset'
    if max(scores) < .5:
        return 'retry_audio', 'no_speech'
    # A single spurious VAD window must not be treated as reliable speech.
    if sum(s >= .5 for s in scores) < 2:
        return 'abstain_audio', 'insufficient_vad_evidence'
    return 'eligible_for_asr', 'provisional_only'


class Regression(unittest.TestCase):
    def setUp(self):
        self.samples = [-1000, 1000] * 640
        self.pcm = self.pack(self.samples)
        self.vad = [.9, .8, .1]

    @staticmethod
    def pack(samples):
        return struct.pack('<' + 'h'*len(samples), *samples)

    def test_valid(self):
        self.assertEqual(assess(self.pcm, self.vad)[0], 'eligible_for_asr')

    def test_empty(self):
        self.assertEqual(assess(b'', [])[1], 'format')

    def test_partial_frame(self):
        self.assertEqual(assess(self.pcm[:-2], self.vad)[1], 'format')

    def test_silence_false_vad(self):
        self.assertEqual(assess(bytes(len(self.pcm)), self.vad)[1], 'low_ac_energy')

    def test_dc_false_vad(self):
        self.assertEqual(assess(self.pack([2000]*1280), self.vad)[1], 'low_ac_energy')

    def test_dc_mixed(self):
        self.assertEqual(assess(self.pack([v+4000 for v in self.samples]), self.vad)[1], 'dc_offset')

    def test_clipping_with_speech(self):
        self.assertEqual(assess(self.pack([32767]*13+self.samples[13:]), self.vad)[1], 'clipping')

    def test_negative_clipping(self):
        self.assertEqual(assess(self.pack([-32768]*13+self.samples[13:]), self.vad)[1], 'clipping')

    def test_no_speech(self):
        self.assertEqual(assess(self.pcm, [.1,.2,.3])[1], 'no_speech')

    def test_single_spike(self):
        self.assertEqual(assess(self.pcm, [.1,.99,.1])[0], 'abstain_audio')

    def test_invalid_vad(self):
        for value in (float('nan'), float('inf'), -1, 1.1, True, None):
            self.assertEqual(assess(self.pcm, [value,.9,.9])[1], 'vad_invalid')

    def test_missing_vad(self):
        self.assertEqual(assess(self.pcm, [.9])[1], 'vad_length')

    def test_quiet(self):
        self.assertEqual(assess(self.pack([-99,99]*640), self.vad)[1], 'low_ac_energy')

    def test_too_long(self):
        self.assertEqual(assess(bytes(960640), [])[1], 'format')


if __name__ == '__main__':
    unittest.main(verbosity=2)
