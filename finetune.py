"""Fine-tune Pascal's instruction model with LoRA and compare it with its base."""
import argparse
import json
import math
from pathlib import Path
import random
import re
import tempfile

from model_runtime import ADAPTER, ROOT, generate, load_base, messages


def encode(tok, turns, limit):
    """Train only on the final assistant reply, including its end-of-turn marker."""
    if len(turns) < 2 or len(turns) % 2 or not all(isinstance(x, str) and x.strip() for x in turns):
        raise ValueError("Expected alternating nonempty user and assistant messages.")
    prompt = tok.apply_chat_template(messages(turns[:-1]), tokenize=True, add_generation_prompt=True)
    full = tok.apply_chat_template(messages(turns), tokenize=True, add_generation_prompt=False)
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Tokenized chat template has incompatible assistant boundaries.")
    if len(full) > limit:
        if len(turns) > 2:
            return encode(tok, turns[2:], limit)
        raise ValueError("Training example exceeds configured context.")
    return full, [-100]*len(prompt) + full[len(prompt):]


def loss_for(model, row):
    import torch
    ids, labels = row
    return model(input_ids=torch.tensor([ids], device=model.device),
                 labels=torch.tensor([labels], device=model.device), use_cache=False).loss


def evaluate(model, tok, cases, encoded):
    import torch
    model.eval()
    total, count = 0., 0
    transcripts = []
    with torch.inference_mode():
        for case, row in zip(cases, encoded):
            n = sum(label != -100 for label in row[1])
            total += loss_for(model, row).item() * n
            count += n
            history = []
            for user in case["turns"][::2]:
                history.append(user)
                answer = generate(model, tok, messages(history), max_new=72)
                history.append(answer)
            passed = bool(re.search(case["check"], answer.strip(), re.I | re.S))
            transcripts.append(dict(conversation=history, passed=passed))
    return dict(reference_loss=total/count, passed=sum(t["passed"] for t in transcripts),
                cases=transcripts)


def run(args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from huggingface_hub import model_info
    recipe = json.loads((ROOT / "training/recipe.json").read_text())
    if args.output.exists():
        raise ValueError("Choose a new output directory to preserve existing weights.")
    torch.manual_seed(recipe["seed"])
    rng = random.Random(recipe["seed"])
    revision = model_info(recipe["model"]).sha
    print(f"Loading {recipe['model']} at {revision}", flush=True)
    base, tok = load_base(recipe["model"], revision)
    config = LoraConfig(r=recipe["rank"], lora_alpha=recipe["alpha"], target_modules=["q_proj", "v_proj"],
                        lora_dropout=0.05, task_type="CAUSAL_LM", revision=revision)
    model = get_peft_model(base, config)
    model.peft_config["default"].revision = revision
    model.print_trainable_parameters()
    cases = json.loads((ROOT / "training/heldout.json").read_text())
    heldout = [encode(tok, case["turns"], recipe["max_length"]) for case in cases]
    texts = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise ValueError("Training data is empty.")
    test_prompts = {case["turns"][-2].strip().casefold() for case in cases}
    rows = []
    for turns in texts:
        for end in range(2, len(turns)+1, 2):
            if turns[end-2].strip().casefold() in test_prompts:
                raise ValueError("An evaluation prompt is present in the training data.")
            rows.append(encode(tok, turns[:end], recipe["max_length"]))
        if not turns or len(turns) % 2:
            raise ValueError("Every training conversation must end in an assistant answer.")
    print("Evaluating the base model", flush=True)
    with model.disable_adapter():
        before = evaluate(model, tok, cases, heldout)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=recipe["learning_rate"])
    accum = recipe["gradient_accumulation"]
    for epoch in range(recipe["epochs"]):
        rng.shuffle(rows)
        for start in range(0, len(rows), accum):
            batch = rows[start:start+accum]
            opt.zero_grad(set_to_none=True)
            for row in batch:
                loss = loss_for(model, row)
                if not math.isfinite(loss.item()):
                    raise ValueError("Training loss became nonfinite.")
                (loss / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            if start % 10 == 0:
                print(f"Epoch {epoch+1}, example {start+1}/{len(rows)}, loss {loss.item():.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "adapter"
        model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
        base = model.unload()
        restored = PeftModel.from_pretrained(base, dest).eval()
        print("Evaluating the reloaded adapter", flush=True)
        after = evaluate(restored, tok, cases, heldout)
        keep = after["passed"] >= before["passed"] and after["reference_loss"] < before["reference_loss"]
        report = dict(base_model=recipe["model"], revision=revision, training_conversations=len(texts),
                      training_replies=len(rows), trainable_parameters=sum(p.numel() for p in trainable),
                      recipe=recipe, base=before, adapter=after, recommended="adapter" if keep else "base")
        (dest / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        dest.rename(args.output)
    print(f"Checks: {before['passed']} -> {after['passed']} / {len(cases)}. Default: {report['recommended']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "training/conversations.jsonl")
    parser.add_argument("--output", type=Path, default=ADAPTER)
    run(parser.parse_args())
