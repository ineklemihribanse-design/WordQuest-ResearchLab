"""Research fixture: reject stale Lena/SpeechLab callbacks.
No real models, Android playback, or product acceptance. Single event loop only.
"""
import unittest


class TurnGuard:
    def __init__(self):
        self.generation = 0
        self.state = 'idle'

    def start(self):
        self.generation += 1
        self.state = 'listening'
        return self.generation

    def cancel(self, token):
        if self._current(token) and self.state not in ('idle', 'done', 'cancelled'):
            self.state = 'cancelled'
            return True
        return False

    def _current(self, token):
        return type(token) is int and token == self.generation and token > 0

    def accept(self, token, event, gate=None):
        if not self._current(token):
            return False
        if self.state == 'listening' and event == 'audio_ready':
            self.state = 'recognizing' if gate is True else 'done'
        elif self.state == 'recognizing' and event == 'transcript_ready':
            self.state = 'reviewing' if gate is True else 'done'
        elif self.state == 'reviewing' and event == 'review_ready':
            self.state = 'reply_pending' if gate is True else 'done'
        elif self.state == 'reply_pending' and event == 'reply_approved':
            self.state = 'playing' if gate is True else 'done'
        elif self.state == 'playing' and event == 'playback_done':
            self.state = 'done'
        else:
            return False
        return True

    def may_play(self, token):
        return self._current(token) and self.state == 'playing'


class Tests(unittest.TestCase):
    def setUp(self):
        self.guard = TurnGuard()
        self.token = self.guard.start()

    def advance(self, *events):
        for event in events:
            self.assertTrue(self.guard.accept(self.token, event, True))

    def test_happy(self):
        self.advance('audio_ready', 'transcript_ready', 'review_ready', 'reply_approved')
        self.assertTrue(self.guard.may_play(self.token))
        self.advance('playback_done')
        self.assertFalse(self.guard.may_play(self.token))

    def test_reject_bad_audio(self):
        self.guard.accept(self.token, 'audio_ready', False)
        self.assertFalse(self.guard.accept(self.token, 'transcript_ready', True))

    def test_reject_bad_transcript(self):
        self.advance('audio_ready')
        self.guard.accept(self.token, 'transcript_ready', False)
        self.assertFalse(self.guard.accept(self.token, 'review_ready', True))

    def test_abstain(self):
        self.advance('audio_ready', 'transcript_ready')
        self.guard.accept(self.token, 'review_ready', False)
        self.assertFalse(self.guard.accept(self.token, 'reply_approved', True))

    def test_explicit_approval(self):
        self.advance('audio_ready', 'transcript_ready', 'review_ready')
        self.assertFalse(self.guard.may_play(self.token))
        self.guard.accept(self.token, 'reply_approved', 1)
        self.assertFalse(self.guard.may_play(self.token))

    def test_cancel_at_each_stage(self):
        events = ('audio_ready', 'transcript_ready', 'review_ready', 'reply_approved')
        for n in range(5):
            self.token = self.guard.start()
            self.advance(*events[:n])
            self.assertTrue(self.guard.cancel(self.token))
            self.assertFalse(self.guard.may_play(self.token))
            for event in events:
                self.assertFalse(self.guard.accept(self.token, event, True))

    def test_stale(self):
        old = self.token
        self.token = self.guard.start()
        self.assertFalse(self.guard.accept(old, 'audio_ready', True))
        self.assertFalse(self.guard.cancel(old))
        self.assertFalse(self.guard.may_play(old))
        self.advance('audio_ready')

    def test_out_of_order(self):
        self.assertFalse(self.guard.accept(self.token, 'reply_approved', True))
        self.advance('audio_ready')
        self.assertFalse(self.guard.accept(self.token, 'audio_ready', True))

    def test_bool_token(self):
        self.assertFalse(self.guard.accept(True, 'audio_ready', True))

    def test_missing_gate(self):
        self.guard.accept(self.token, 'audio_ready')
        self.assertEqual(self.guard.state, 'done')


if __name__ == '__main__':
    unittest.main(verbosity=2)
