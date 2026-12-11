import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from dialogues import ROOT, examples
from pascal import (Pascal, Tokenizer, prepare, pack, prompt_ids, reply, load, save, DEFAULT,
                    USER, BOT, END, UNK, words)
from littlegrad import cross_entropy


class PascalTests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer.learn([["hello", "hello there"], ["my name", "your name"]])

    def test_roles_and_truncation(self):
        ids = prompt_ids(self.tok, ["hello", "hello there", "my name"], 6)
        self.assertEqual(ids, [USER, *self.tok.encode("my name"), END, BOT])
        ids = prompt_ids(self.tok, ["hello " * 200], 12)
        self.assertEqual(len(ids), 12)
        self.assertEqual(self.tok.encode("<assistant>"), [UNK]*3)

    def test_mask_and_causality(self):
        row = prepare(self.tok, ["hello", "hello there", "my name", "your name"], 40)
        ids, positions, labels = pack([row])
        self.assertEqual(ids[positions][0], BOT)
        self.assertEqual(labels.tolist(), self.tok.encode("your name") + [END])
        model = Pascal(len(self.tok.vocabulary), np.random.default_rng(19), width=8, heads=2)
        logits = model(ids)
        altered = ids.copy()
        altered[0, -1] = UNK
        np.testing.assert_allclose(model(altered).data[:, :-1], logits.data[:, :-1])
        cross_entropy(model(ids, positions), labels).backward()
        self.assertTrue(all(np.isfinite(p.grad).all() for p in model.parameters()))

    def test_checkpoint_round_trip(self):
        model = Pascal(len(self.tok.vocabulary), np.random.default_rng(30), width=8, heads=2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bot.npz"
            save(path, model, self.tok)
            restored, tok = load(path)
            self.assertEqual(tok.vocabulary, self.tok.vocabulary)
            ids = np.array([[USER, END, BOT]])
            np.testing.assert_allclose(model(ids).data, restored(ids).data, atol=0.01)

    def test_held_out_histories(self):
        train, probes = examples()
        used = {tuple(map(str.lower, row[:-1])) for row in train}
        blind = json.loads((ROOT / "evaluation.json").read_text(encoding="utf-8"))
        self.assertTrue(all(tuple(map(str.lower, history)) not in used for history, _ in probes + blind))

    def test_shipped_weights(self):
        model, tok = load(DEFAULT)
        self.assertIn("gravity", words(reply(model, tok, ["what is gravity"])))
        self.assertTrue(reply(model, tok, ["hello"]))


if __name__ == "__main__":
    unittest.main()
