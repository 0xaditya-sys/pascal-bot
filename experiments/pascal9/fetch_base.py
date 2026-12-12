"""Resolve and verify the exact public GGUF used for this run."""
import hashlib
import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

repo = "unsloth/Qwen3.5-9B-GGUF"
name = "Qwen3.5-9B-Q4_K_M.gguf"
info = HfApi().model_info(repo, files_metadata=True)
entry = next(f for f in info.siblings if f.rfilename == name)
path = Path(hf_hub_download(repo, name, revision=info.sha, local_dir=os.environ["RUNNER_TEMP"]))
with path.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
if digest != entry.lfs.sha256:
    raise ValueError("Incorrect GGUF checksum")
with open(os.environ["GITHUB_ENV"], "a") as env:
    print(f"BASE_REVISION={info.sha}\nBASE_SHA256={digest}\nBASE_FILE={path}", file=env)
