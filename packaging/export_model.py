"""Export the evaluated choice in a format the GGUF converter can read."""
import json
from pathlib import Path
import shutil
import sys

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def export(destination):
    adapter = ROOT / "models/pascal-1.5b"
    report = json.loads((adapter / "evaluation.json").read_text())
    name, revision = report["base_model"], report["revision"]
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, use_safetensors=True,
                                                 torch_dtype=torch.float32, low_cpu_mem_usage=True)
    if report["recommended"] == "adapter":
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    model.half().save_pretrained(destination, safe_serialization=True)
    AutoTokenizer.from_pretrained(name, revision=revision).save_pretrained(destination)
    license_file = hf_hub_download(name, "LICENSE", revision=revision)
    shutil.copyfile(license_file, "QWEN-LICENSE.txt")
    print("Exported", name, revision, report["recommended"])


if __name__ == "__main__":
    export(Path(sys.argv[1]))
