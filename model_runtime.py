"""Shared loading and dialogue formatting for the pretrained Pascal model."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = ROOT / "models" / "pascal-1.5b"
SYSTEM = ("You are Pascal, a helpful conversational assistant. Answer the question directly. "
          "Use plain language and concrete examples when they help. Respect requested formats. "
          "Use the conversation history for follow-ups. Ask when essential information is missing.")


def messages(turns):
    return [{"role": "system", "content": SYSTEM}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": content}
        for i, content in enumerate(turns)
    ]


def load_base(model_id, revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype, use_safetensors=True, low_cpu_mem_usage=True
    ).to(device)
    return model, tok


def load_chat(model_id=None, adapter=None):
    from peft import PeftModel
    if model_id and adapter:
        raise ValueError("Choose either an explicit base model or an adapter.")
    if model_id is None and adapter is None and (ADAPTER / "evaluation.json").exists():
        report = json.loads((ADAPTER / "evaluation.json").read_text())
        if report["recommended"] == "adapter":
            adapter = ADAPTER
    if adapter:
        config = json.loads((Path(adapter) / "adapter_config.json").read_text())
        model, tok = load_base(config["base_model_name_or_path"], config["revision"])
        return PeftModel.from_pretrained(model, adapter).eval(), tok, "Pascal 1.5B adapter"
    model, tok = load_base(model_id or MODEL)
    return model.eval(), tok, model_id or MODEL


def make_input(tokenizer, history, context, reserve):
    retained = list(history)
    while True:
        ids = tokenizer.apply_chat_template(retained, tokenize=True, add_generation_prompt=True,
                                            return_tensors="pt")
        if ids.shape[-1] + reserve <= context:
            return ids
        if len(retained) < 4:
            raise ValueError("Message exceeds the context limit. Shorten it or start a new chat.")
        del retained[1:3]


def generate(model, tokenizer, history, max_new=256):
    import torch
    context = min(model.config.max_position_embeddings, 8192)
    ids = make_input(tokenizer, history, context, max_new).to(model.device)
    with torch.inference_mode():
        tokens = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
            do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(tokens[0, ids.shape[-1]:], skip_special_tokens=True).strip()
