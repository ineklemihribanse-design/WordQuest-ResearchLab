"""Research-only PCM transport and teacher feedback contract; synthetic fixtures.
No model inference, Android acceptance, network, or production changes.
Run: python joint_pcm_contract_v1.py
"""
import math
import struct
import unittest

RATE = 16000
FRAME = 320  # 20 ms, mono signed little-endian PCM16


class ContractError(ValueError):
    pass


class Turn:
    def __init__(self):
        self.frames = []
        self.closed = False

    def append(self, seq, start_sample, pcm, rate=RATE, channels=1):
        if self.closed or rate != RATE or channels != 1:
            raise ContractError('closed or unsupported format')
        if type(seq) is not int or type(start_sample) is not int:
            raise ContractError('invalid sequence or sample clock')
        if seq != len(self.frames) or start_sample != seq * FRAME:
            raise ContractError('gap, duplicate or clock mismatch')
        if not isinstance(pcm, bytes) or len(pcm) != FRAME * 2:
            raise ContractError('invalid PCM frame')
        if seq >= 1500:
            raise ContractError('turn exceeds 30 seconds')
        self.frames.append(pcm)

    def finish(self, *, vad_speech, asr_ok, teacher_gate, cancelled=False):
        if self.closed:
            raise ContractError('turn already finalized')
        self.closed = True
        raw = b''.join(self.frames)
        self.frames.clear()
        if cancelled:
            return 'cancelled'
        if not raw or vad_speech is not True:
            return 'retry_audio'
        samples = struct.unpack('<' + 'h' * (len(raw) // 2), raw)
        rms = math.sqrt(sum(x*x for x in samples) / len(samples))
        clipped = sum(abs(x) >= 32760 for x in samples) / len(samples)
        # Provisional synthetic fixture thresholds, not calibrated quality metrics.
        if rms < 100 or clipped >= 0.01:
            return 'retry_audio'
        if asr_ok is not True:
            return 'retry_transcript'
        if teacher_gate is not True:
            return 'abstain_feedback'
        return 'eligible_for_review'  # never authorizes automatic diagnosis/TTS


def frame(value=1000):
    return struct.pack('<' + 'h' * FRAME, *[value if i % 2 else -value for i in range(FRAME)])


class ContractTests(unittest.TestCase):
    def turn(self, value=1000):
        t = Turn()
        t.append(0, 0, frame(value))
        t.append(1, FRAME, frame(value))
        return t

    def result(self, t=None, **kwargs):
        return (t if t is not None else self.turn()).finish(**dict(
            dict(vad_speech=True, asr_ok=True, teacher_gate=True), **kwargs))

    def test_valid(self): self.assertEqual(self.result(), 'eligible_for_review')
    def test_silence(self): self.assertEqual(self.result(self.turn(0)), 'retry_audio')
    def test_clipping(self): self.assertEqual(self.result(self.turn(32767)), 'retry_audio')
    def test_empty(self): self.assertEqual(self.result(Turn()), 'retry_audio')
    def test_vad(self): self.assertEqual(self.result(vad_speech=False), 'retry_audio')
    def test_asr(self): self.assertEqual(self.result(asr_ok=False), 'retry_transcript')
    def test_teacher(self): self.assertEqual(self.result(teacher_gate=False), 'abstain_feedback')
    def test_missing_gate(self): self.assertEqual(self.result(teacher_gate=None), 'abstain_feedback')
    def test_truthy_gate(self): self.assertEqual(self.result(teacher_gate=1), 'abstain_feedback')
    def test_cancel(self): self.assertEqual(self.result(cancelled=True), 'cancelled')
    def test_duplicate(self):
        with self.assertRaises(ContractError): self.turn().append(1, FRAME, frame())
    def test_gap(self):
        with self.assertRaises(ContractError): self.turn().append(3, 3*FRAME, frame())
    def test_clock(self):
        with self.assertRaises(ContractError): self.turn().append(2, 1, frame())
    def test_rate(self):
        with self.assertRaises(ContractError): Turn().append(0, 0, frame(), rate=48000)
    def test_channels(self):
        with self.assertRaises(ContractError): Turn().append(0, 0, frame(), channels=2)
    def test_size(self):
        with self.assertRaises(ContractError): Turn().append(0, 0, b'\x00')
    def test_replay(self):
        t = self.turn(); self.result(t)
        with self.assertRaises(ContractError): self.result(t)
    def test_closed(self):
        t = self.turn(); self.result(t)
        with self.assertRaises(ContractError): t.append(2, 2*FRAME, frame())
    def test_duration(self):
        t = Turn(); pcm = frame()
        for i in range(1500): t.append(i, i*FRAME, pcm)
        with self.assertRaises(ContractError): t.append(1500, 1500*FRAME, pcm)
    def test_boolean_seq(self):
        with self.assertRaises(ContractError): Turn().append(False, 0, frame())
    def test_clear(self):
        t = self.turn(); self.result(t); self.assertEqual(t.frames, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
