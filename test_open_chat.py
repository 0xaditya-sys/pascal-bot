import unittest
import numpy as np
from open_chat import make_input


class StubTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return np.zeros((1, sum(len(m["content"].split()) + 1 for m in messages) + 1))


class HistoryTests(unittest.TestCase):
    def test_truncation_keeps_turn_pairs_and_system(self):
        tok = StubTokenizer()
        history = [{"role": role, "content": word} for role, word in
                   [("system", "assistant"), ("user", "one"), ("assistant", "first"),
                    ("user", "two"), ("assistant", "second"), ("user", "three")]]
        ids = make_input(tok, history, 12, 3)
        self.assertLessEqual(ids.shape[-1], 9)
        self.assertEqual(tok.messages, history[:1] + history[3:])
        self.assertEqual(len(history), 6)

    def test_overlong_message(self):
        history = [{"role": "system", "content": "assistant"}, {"role": "user", "content": "a " * 50}]
        with self.assertRaises(ValueError):
            make_input(StubTokenizer(), history, 12, 3)
