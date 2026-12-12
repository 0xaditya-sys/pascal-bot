"""Resolve and verify the exact public GGUF used for this run."""
import hashlib
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

repo = "unsloth/Qwen3.5-9B-GGUF"
name = "Qwen3.5-9B-Q4_K_M.gguf"
revision = "3885219b6810b007914f3a7950a8d1b469d598a5"
checksum = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
path = Path(hf_hub_download(repo, name, revision=revision, local_dir=os.environ["RUNNER_TEMP"]))
with path.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
if digest != checksum:
    raise ValueError("Incorrect GGUF checksum")
with open(os.environ["GITHUB_ENV"], "a") as env:
    print(f"BASE_REVISION={revision}\nBASE_SHA256={digest}\nBASE_FILE={path}", file=env)
