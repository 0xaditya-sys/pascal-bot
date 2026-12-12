import json
from pathlib import Path

r = json.loads(Path("results/evaluation.json").read_text())
repo = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF"
url = f"{repo}/resolve/{r['base_revision']}/{r['base_file']}"
print(f"""This compact output-layer LoRA was trained on the text-only 4-bit Qwen3.5-9B checkpoint.
It uses {r['parameters']:,} learned coefficients. The transformer backbone was frozen.
Training used {r['training_replies']} replies and {r['training_tokens']} target tokens. Eight separate validation replies selected epoch {r['selected_epoch']} and scale {r['selected_scale']}. The attached JSON includes every scored chat.
General chat checks passed: {r['groups']['general']['base']} before and {r['groups']['general']['tuned']} after out of 12. Fictional record-review checks passed: {r['groups']['record_review']['base']} before and {r['groups']['record_review']['tuned']} after out of 8. These small tests measure only the listed tasks.

**Measured results:** original {r['base_checks']}/{len(r['base'])}, tuned {r['tuned_checks']}/{len(r['tuned'])} on the same simple checks.
Reference-answer token loss: {r['base_nll']:.3f} before and {r['tuned_nll']:.3f} after.
The selection rule recommends **{r['recommendation']}**. This experiment does not replace Pascal 1.5B.

To reproduce chat, download [the exact base GGUF]({url}) and the attached adapter into the same folder. Using llama.cpp {r['runtime']}:

    llama-server -m {r['base_file']} --lora pascal-9b-output-lora.gguf --reasoning off -c 2048

Open http://localhost:8080. Omit the --lora option and its filename to compare the original model.
Base SHA-256: `{r['base_sha256']}`. [Original Qwen model and license](https://huggingface.co/Qwen/Qwen3.5-9B).
""")
