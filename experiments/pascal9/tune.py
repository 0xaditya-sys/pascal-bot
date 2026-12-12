"""CPU output-projection LoRA for a frozen Qwen3.5 GGUF."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ADDRESS = "http://127.0.0.1:8787"
SYSTEM = "You are Pascal, a helpful conversational assistant. Answer directly and use the conversation history. Ask for clarification when essential information is missing."


def post(endpoint, data):
    req = Request(ADDRESS + endpoint, data=json.dumps(data).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as resp:
        return json.load(resp)


@contextmanager
def server(executable, model, *options):
    args = [executable, "-m", str(model), "-c", "2048", "-b", "512", "-ub", "512",
            "-np", "1", "-t", "4", "--host", "127.0.0.1", "--port", "8787",
            "--reasoning", "off", *options]
    with open("llama-server.log", "a") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited during startup")
                try:
                    with urlopen(ADDRESS + "/health", timeout=3) as resp:
                        if resp.status == 200:
                            break
                except URLError:
                    time.sleep(1)
            else:
                raise RuntimeError("llama-server readiness timed out")
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def messages(turns):
    return [{"role": "system", "content": SYSTEM}] + [
        {"role": "assistant" if i % 2 else "user", "content": t} for i, t in enumerate(turns)
    ]


def features(rows):
    xs, ys = [], []
    for i, turns in enumerate(rows):
        prompt = post("/apply-template", {"messages": messages(turns[:-1]),
                      "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        if prompt.endswith("<think>\n"):
            raise ValueError("Expected direct-answer template; found open thinking block")
        prefix = post("/tokenize", {"content": prompt, "parse_special": True})["tokens"]
        target = post("/tokenize", {"content": turns[-1], "parse_special": False})["tokens"]
        stop = post("/tokenize", {"content": "<|im_end|>", "parse_special": True})["tokens"]
        if len(stop) != 1:
            raise ValueError("Missing Qwen end-of-turn token")
        seq = prefix + target
        vectors = np.asarray(post("/embeddings", {"input": seq})[0]["embedding"], np.float32)
        if vectors.shape != (len(seq), 4096):
            raise ValueError(f"Unexpected output states: {vectors.shape} for {len(seq)} tokens")
        xs.append(vectors[len(prefix)-1:].copy())
        ys.extend(target + stop)
        if (i + 1) % 10 == 0:
            print(f"Cached {i+1}/{len(rows)} assistant replies", flush=True)
    return np.concatenate(xs), np.asarray(ys)


def output_scores(model, x, active):
    """Aggregate all unmodified vocabulary logits exactly in bounded memory."""
    reader = gguf.GGUFReader(model)
    head = next(t for t in reader.tensors if t.name == "output.weight")
    hidden, vocab = map(int, head.shape)
    if hidden != x.shape[1] or head.data.shape[0] != vocab:
        raise ValueError("Output projection is not stored in token-major rows")
    base = np.empty((len(x), len(active)), np.float32)
    background = np.full(len(x), -np.inf, np.float32)
    for start in range(0, vocab, 1024):
        end = min(start+1024, vocab)
        w = gguf.quants.dequantize(head.data[start:end], head.tensor_type)
        logits = x @ w.T
        lo, hi = np.searchsorted(active, [start, end])
        ix = active[lo:hi] - start
        base[:, lo:hi] = logits[:, ix]
        logits[:, ix] = -np.inf
        peak = logits.max(1)
        background = np.logaddexp(background, peak + np.log(np.exp(logits-peak[:, None]).sum(1)))
    return base, background, vocab


def objective(logits, background, y):
    peak = np.maximum(logits.max(1), background)
    probs = np.exp(logits - peak[:, None])
    denom = probs.sum(1) + np.exp(background - peak)
    losses = peak + np.log(denom) - logits[np.arange(len(y)), y]
    probs /= denom[:, None]
    probs[np.arange(len(y)), y] -= 1
    return losses, probs / len(y)


def fit(x, base, bg, targets, rank=8):
    rng = np.random.default_rng(41)
    width, classes = x.shape[1], base.shape[1]
    a = rng.normal(0, 0.01, (width, rank)).astype(np.float32)
    b = np.zeros((rank, classes), np.float32)
    means = [np.zeros_like(p) for p in (a, b)]
    variances = [np.zeros_like(p) for p in (a, b)]
    step = 0
    for epoch in range(3):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 32):
            ix = order[start:start+32]
            z = x[ix] @ a
            _, g = objective(base[ix] + z @ b, bg[ix], targets[ix])
            grads = (x[ix].T @ (g @ b.T), z.T @ g)
            step += 1
            for j, (p, grad) in enumerate(zip((a, b), grads)):
                means[j] = 0.9 * means[j] + 0.1 * grad
                variances[j] = 0.999 * variances[j] + 0.001 * grad**2
                update = means[j] / (1-0.9**step) / (np.sqrt(variances[j]/(1-0.999**step)) + 1e-8)
                p -= 0.0005 * update
        loss = objective(base + (x @ a) @ b, bg, targets)[0].mean()
        print(f"Epoch {epoch+1}, training NLL {loss:.4f}", flush=True)
    return a, b


def write_adapter(path, a, b, active, vocab):
    # GGUF serializes NumPy dimensions in reverse order.
    rank = a.shape[1]
    full = np.zeros((vocab, rank), dtype=np.float16)
    full[active] = b.T
    out = gguf.GGUFWriter(path, "qwen35")
    out.add_type(gguf.GGUFType.ADAPTER)
    out.add_string(gguf.Keys.Adapter.TYPE, "lora")
    out.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
    out.add_name("Pascal 9B text output adapter")
    out.add_tensor("output.weight.lora_a", np.ascontiguousarray(a.T, dtype=np.float16))
    out.add_tensor("output.weight.lora_b", full)
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


def chat_tests(cases):
    result = []
    for case in cases:
        history = []
        for user in case["turns"][::2]:
            history.append(user)
            data = post("/v1/chat/completions", dict(messages=messages(history), temperature=0,
                        max_tokens=160, seed=41, chat_template_kwargs={"enable_thinking": False}))
            answer = data["choices"][0]["message"]["content"] or ""
            history.append(answer)
        result.append(dict(conversation=history, passed=bool(re.search(case["check"], answer, re.I|re.S))))
        print(f"Chat case {len(result)}/{len(cases)} complete", flush=True)
    return result


def run(args):
    dialogs = [json.loads(l) for l in (ROOT/"training/conversations.jsonl").read_text().splitlines() if l]
    rows = [d[:end] for d in dialogs for end in range(2, len(d)+1, 2)]
    cases = json.loads((Path(__file__).with_name("checks.json")).read_text())
    if {t[-2].casefold() for t in rows} & {q.casefold() for c in cases for q in c["turns"][::2]}:
        raise ValueError("Overlap between training and evaluation questions")
    args.output.mkdir(exist_ok=False, parents=True)
    adapter = args.output/"pascal-9b-output-lora.gguf"
    with server(args.server, args.model):
        baseline = chat_tests(cases)
    with server(args.server, args.model, "--embedding", "--pooling", "none"):
        x, y = features(rows)
        hx, hy = features([c["turns"] for c in cases])
    # Only training targets receive learned output rows. Held-out targets have
    # zero adapter rows unless they also occurred in training.
    train_ids = np.unique(y)
    all_ids = np.union1d(train_ids, hy)
    base, bg, vocab = output_scores(args.model, np.concatenate([x, hx]), all_ids)
    ti = np.searchsorted(all_ids, train_ids)
    held_only = np.setdiff1d(np.arange(len(all_ids)), ti)
    train_bg = bg[:len(x)].copy()
    for j in held_only:
        train_bg = np.logaddexp(train_bg, base[:len(x), j])
    a, b = fit(x, base[:len(x), ti], train_bg, np.searchsorted(train_ids, y))
    write_adapter(adapter, a, b, train_ids, vocab)
    val = base[len(x):].copy()
    hy_index = np.searchsorted(all_ids, hy)
    before = float(objective(val, bg[len(x):], hy_index)[0].mean())
    val[:, ti] += (hx @ a.astype(np.float16).astype(np.float32)) @ b.astype(np.float16).astype(np.float32)
    after = float(objective(val, bg[len(x):], hy_index)[0].mean())
    with server(args.server, args.model, "--lora", str(adapter)):
        tuned = chat_tests(cases)
    base_count = sum(t["passed"] for t in baseline)
    tuned_count = sum(t["passed"] for t in tuned)
    result = dict(base_revision=os.environ["BASE_REVISION"], base_file=args.model.name,
                  base_sha256=os.environ["BASE_SHA256"], runtime=os.environ["LLAMA_TAG"],
                  training_replies=len(rows), training_tokens=len(y), learned_output_tokens=len(train_ids),
                  parameters=a.size+b.size, base_nll=before, tuned_nll=after,
                  base_checks=base_count, tuned_checks=tuned_count, base=baseline, tuned=tuned,
                  recommendation="adapter" if tuned_count >= base_count and after < before else "base")
    (args.output/"evaluation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(f"Checks {base_count} -> {tuned_count}. NLL {before:.4f} -> {after:.4f}. Recommend {result['recommendation']}.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args())
