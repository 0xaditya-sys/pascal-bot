import json
from pathlib import Path
import unittest

from finetune import encode
from model_runtime import messages


class TemplateTokenizer:
    def apply_chat_template(self, turns, *, tokenize, add_generation_prompt):
        assert tokenize
        parts = [f"[{m['role']}] {m['content']} [end]" for m in turns]
        if add_generation_prompt:
            parts.append("[assistant]")
        return " ".join(parts).split()


class FineTuneTests(unittest.TestCase):
    def test_assistant_only_with_multiturn_context(self):
        tok = TemplateTokenizer()
        turns = ["My color is red.", "Understood.", "Which color?", "Red."]
        tokens, labels = encode(tok, turns, 200)
        self.assertEqual([x for x in labels if x != -100], ["Red.", "[end]"])
        self.assertEqual(tokens[:len(tokens)-2], tok.apply_chat_template(
            messages(turns[:-1]), tokenize=True, add_generation_prompt=True))
        short = encode(tok, turns[-2:], 200)
        self.assertEqual(encode(tok, turns, len(short[0])), short)

    def test_invalid_and_oversized_turns(self):
        for turns in (["hello"], ["hello", ""], ["hello", "hi"]):
            with self.assertRaises(ValueError):
                encode(TemplateTokenizer(), turns, limit=1)

    def test_examples_and_heldout_questions_are_disjoint(self):
        root = Path(__file__).parent / "training"
        turns = [json.loads(line) for line in (root/"conversations.jsonl").read_text().splitlines()]
        prompts = {q.casefold() for chat in turns for q in chat[::2]}
        cases = json.loads((root/"heldout.json").read_text())
        for case in cases:
            for question in case["turns"][::2]:
                self.assertNotIn(question.casefold(), prompts)
            self.assertRegex(case["turns"][-1], "(?is)" + case["check"])


if __name__ == "__main__":
    unittest.main()
