"""Pascal, a small conversational GPT trained with LittleGrad."""
import argparse
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from littlegrad import (Module, Embedding, TransformerBlock, Sequential, LayerNorm,
                        Linear, AdamW, cross_entropy, no_grad)
from dialogues import examples

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "pascal.npz"
PAD, USER, BOT, END, UNK = range(5)
SPECIAL = ["<pad>", "<user>", "<assistant>", "<end>", "<unknown>"]


def words(text):
    return re.findall(r"[\w]+|[^\w\s]", text.lower())


class Tokenizer:
    def __init__(self, vocabulary):
        self.vocabulary = list(vocabulary)
        self.index = {word: i for i, word in enumerate(self.vocabulary)}
        if self.vocabulary[:5] != SPECIAL or len(self.index) != len(self.vocabulary):
            raise ValueError("invalid vocabulary")

    @classmethod
    def learn(cls, conversations):
        vocab = {word for chat in conversations for turn in chat for word in words(turn)}
        return cls(SPECIAL + sorted(vocab))

    def encode(self, text):
        return [self.index.get(word, UNK) for word in words(text)]

    def decode(self, ids):
        s = " ".join(self.vocabulary[i] for i in ids)
        s = re.sub(r"\s+([.,?!:;])", r"\1", s)
        s = re.sub(r"\bi\b", "I", s)
        for name in ("pascal", "littlegrad", "python", "ai", "earth"):
            proper = {"littlegrad": "LittleGrad", "ai": "AI"}.get(name, name.title())
            s = re.sub(r"\b" + name + r"\b", proper, s)
        return re.sub(r"(^|[.!?] )([a-z])", lambda m: m[1]+m[2].upper(), s)


class Pascal(Module):
    def __init__(self, vocab_size, rng, context=96, width=40, heads=4, layers=2):
        self.config = dict(context=context, width=width, heads=heads, layers=layers)
        self.token = Embedding(vocab_size, width, rng)
        self.position = Embedding(context, width, rng)
        self.role = Embedding(2, width, rng)
        self.blocks = Sequential(*(TransformerBlock(width, heads, 3*width, causal=True, rng=rng)
                                   for _ in range(layers)))
        self.norm = LayerNorm(width)
        self.head = Linear(width, vocab_size, rng)

    def forward(self, ids, positions=None):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.config["context"]:
            raise ValueError("token batch exceeds context")
        offsets = np.arange(ids.shape[1])[None, :]
        boundary = (ids == USER) | (ids == BOT)
        last = np.maximum.accumulate(np.where(boundary, offsets, 0), axis=1)
        role = (np.take_along_axis(ids, last, axis=1) == BOT).astype(int)
        x = self.token(ids) + self.position(offsets - last) + self.role(role)
        x = self.norm(self.blocks(x))
        return self.head(x if positions is None else x[positions])


def prompt_ids(tok, history, limit):
    """History ends in a user message; discard oldest complete pairs first."""
    if not history or len(history) % 2 != 1 or limit < 3:
        raise ValueError("expected an alternating conversation ending in a user turn")
    pieces = [[USER if i % 2 == 0 else BOT, *tok.encode(turn), END]
              for i, turn in enumerate(history)]
    while len(pieces) > 1 and sum(map(len, pieces)) + 1 > limit:
        del pieces[:2]
    if len(pieces[-1]) + 1 > limit:
        pieces[-1] = [USER, *pieces[-1][1:-1][-(limit-3):], END] if limit > 3 else [USER, END]
    return [i for piece in pieces for i in piece] + [BOT]


def prepare(tok, conversation, context):
    answer = tok.encode(conversation[-1]) + [END]
    if len(answer) > context - 3:
        raise ValueError("answer is too long for the training context")
    prefix = prompt_ids(tok, conversation[:-1], context - len(answer) + 1)
    return prefix + answer[:-1], len(prefix) - 1, answer


def pack(rows):
    ids = np.full((len(rows), max(len(r[0]) for r in rows)), PAD)
    rr, cc, labels = [], [], []
    for i, (seq, start, answer) in enumerate(rows):
        ids[i, :len(seq)] = seq
        rr.extend([i]*len(answer))
        cc.extend(range(start, start + len(answer)))
        labels.extend(answer)
    return ids, (np.array(rr), np.array(cc)), np.array(labels)


def save(path, model, tok):
    meta = json.dumps(dict(version=1, config=model.config, vocabulary=tok.vocabulary))
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as out:
            params = {f"p{i}": p.data.astype(np.float16) for i, p in enumerate(model.parameters())}
            np.savez_compressed(out, metadata=meta, **params)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta["version"] != 1:
            raise ValueError("unsupported checkpoint")
        tok = Tokenizer(meta["vocabulary"])
        model = Pascal(len(tok.vocabulary), np.random.default_rng(0), **meta["config"])
        params = model.parameters()
        if len(data.files) != len(params) + 1:
            raise ValueError("incomplete checkpoint")
        for i, p in enumerate(params):
            arr = data[f"p{i}"]
            if arr.shape != p.shape or not np.isfinite(arr).all():
                raise ValueError("invalid parameter")
            p.data = arr.astype(np.float64)
    return model.eval(), tok


def reply(model, tok, history, temperature=0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    context = model.config["context"]
    prefix = prompt_ids(tok, history, context - 24)
    generated = []
    with no_grad():
        for _ in range(min(48, context - len(prefix) + 1)):
            ids = np.array([prefix + generated])
            scores = model(ids, (slice(None), -1)).data[0].copy()
            scores[[PAD, USER, BOT, UNK]] = -np.inf
            if temperature == 0:
                nxt = int(scores.argmax())
            else:
                probs = np.exp((scores - scores.max()) / temperature)
                nxt = int(rng.choice(len(scores), p=probs / probs.sum()))
            if nxt == END:
                break
            generated.append(nxt)
    return tok.decode(generated)


def train(args):
    conversations, _ = examples()
    if args.data:
        with Path(args.data).open(encoding="utf-8") as f:
            for line in f:
                turns = json.loads(line)
                if not isinstance(turns, list) or not turns or len(turns) % 2 or not all(isinstance(t, str) and t.strip() for t in turns):
                    raise ValueError("each line must be a JSON array of alternating nonempty user/assistant strings")
                conversations.append(turns)
    rng = np.random.default_rng(args.seed)
    tok = Tokenizer.learn(conversations)
    model = Pascal(len(tok.vocabulary), rng)
    rows = [prepare(tok, c, model.config["context"]) for c in conversations]
    # Vary phrasing and context length across epochs. Keep assistant targets intact.
    prefixes = ("", "hey ", "please ", "pascal ", "hi there ", "could you help me ", "so ")
    suffixes = ("", " please", " for me", " in simple words", " today", " again", "?")
    for c in conversations:
        for _ in range(4):
            chat = list(c)
            chat[-2] = rng.choice(prefixes) + chat[-2] + rng.choice(suffixes)
            seq, first, labels = prepare(tok, chat, model.config["context"])
            # Teach the model to read around unfamiliar words in the user's turn.
            user_start = max(i for i, token in enumerate(seq[:first]) if token == USER)
            for j in range(user_start + 1, first - 1):
                if rng.random() < 0.08:
                    seq[j] = UNK
            rows.append((seq, first, labels))
    opt = AdamW(model.parameters(), lr=0.002)
    for step in range(1, args.steps + 1):
        ids, pos, labels = pack([rows[i] for i in rng.integers(len(rows), size=16)])
        opt.zero_grad()
        loss = cross_entropy(model(ids, pos), labels)
        loss.backward()
        opt.lr = 0.002 * (1 - 0.7 * step / args.steps)
        opt.step()
        if step % 200 == 0 or step == args.steps:
            print(f"Step {step}: answer-token loss {loss.data.item():.3f}", flush=True)
    save(args.weights, model, tok)
    print(f"{len(rows)} examples; {sum(p.data.size for p in model.parameters()):,} parameters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "chat", "eval"):
        sub = commands.add_parser(name)
        sub.add_argument("--weights", type=Path, default=DEFAULT)
        if name == "train":
            sub.add_argument("--steps", type=int, default=2200)
            sub.add_argument("--seed", type=int, default=19)
            sub.add_argument("--data", help="extra dialogues in JSON Lines format")
        if name == "chat":
            sub.add_argument("--prompt", help="answer once and exit")
            sub.add_argument("--temperature", type=float, default=0)
    args = parser.parse_args()
    if args.command == "train":
        if args.steps < 1:
            parser.error("use at least one training step")
        train(args)
        return
    model, tok = load(args.weights)
    if args.command == "eval":
        tests = json.loads((ROOT / "evaluation.json").read_text(encoding="utf-8"))
        hits = 0
        for history, expected in tests:
            answer = reply(model, tok, history)
            hits += words(answer) == words(expected)
            print(f"{history[-1]} -> {answer}")
        print(f"Exact replies: {hits}/{len(tests)}")
        return
    if not np.isfinite(args.temperature) or args.temperature < 0:
        parser.error("temperature must be finite and nonnegative")
    if args.prompt is not None:
        if not args.prompt.strip():
            parser.error("prompt must contain a message")
        print(reply(model, tok, [args.prompt], args.temperature))
        return
    history = []
    print("Pascal is ready. Commands: /reset, /quit")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt == "/quit":
            break
        if prompt == "/reset":
            history.clear()
            continue
        if prompt:
            answer = reply(model, tok, history + [prompt], args.temperature)
            print("Pascal:", answer)
            history.extend((prompt, answer))
            history = history[-20:]


if __name__ == "__main__":
    main()
