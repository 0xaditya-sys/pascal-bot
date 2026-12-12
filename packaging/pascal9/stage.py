"""Stage permanent release assets under GitHub's per-file limit."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

tag, url = sys.argv[1:]
model = Path("Pascal-9B.gguf")
directory = Path("assets")
directory.mkdir()
sha = hashlib.sha256()
part_prefix = model.name + ".part"
with model.open("rb") as source:
    remaining = model.stat().st_size
    number = 0
    while remaining:
        size = min(remaining, 1800 * 1024**2)
        number += 1
        with (directory / f"{part_prefix}{number:02}").open("wb") as output:
            for offset in range(0, size, 8 * 1024**2):
                data = source.read(min(8 * 1024**2, size - offset))
                if not data:
                    raise EOFError("Short GGUF")
                output.write(data)
                sha.update(data)
        remaining -= size
second = hashlib.sha256()
for path in sorted(directory.glob(part_prefix + "*")):
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            second.update(block)
if sha.digest() != second.digest():
    raise ValueError("Distribution parts differ from model")
digest = sha.hexdigest()
release = f"https://github.com/0xaditya-sys/pascal-bot/releases/download/{tag}"
commands = []
for i in range(1, number + 1):
    part = f"{part_prefix}{i:02}"
    commands.extend([f"echo Downloading part {i} of {number}...",
                     f'curl.exe --fail --location --output - "{release}/{part}" >> "%PASCAL_TEMP%"',
                     "if errorlevel 1 goto failed"])
cmd = Path(__file__).with_name("download.cmd").read_text().replace("PART_COMMANDS", "\n".join(commands))
cmd = cmd.replace("MODEL_SHA256", digest)
(directory / "Download-Pascal-9B.cmd").write_bytes(cmd.replace("\n", "\r\n").encode("ascii"))
(directory / "SHA256SUMS.txt").write_text(f"{digest}  {model.name}\n")
for filename in ("standalone-evaluation.json", "selected/evaluation.json", "QWEN-LICENSE.txt"):
    shutil.copyfile(filename, directory / Path(filename).name)
report = json.loads(Path("standalone-evaluation.json").read_text())
notes = f"""**[Download Pascal-9B.gguf]({url})** ({model.stat().st_size / 1e9:.2f} GB). This direct GitHub Actions download requires sign-in and is available for 30 days.

**Permanent Windows download:** Save [Download-Pascal-9B.cmd]({release}/Download-Pascal-9B.cmd) to the folder where you want the model. Double-click it. It downloads the release parts, checks SHA-256 and saves one standalone Pascal-9B.gguf. Allow at least {model.stat().st_size / 1e9:.2f} GB of free space.

**Linux or macOS:** Download every .part file from this release into an empty folder. Run `cat Pascal-9B.gguf.part* > Pascal-9B.gguf` and `shasum -a 256 -c SHA256SUMS.txt` after downloading the checksum file.

Open the model in llama.cpp with `llama-server -m Pascal-9B.gguf --reasoning off -c 2048` and visit http://localhost:8080. The file includes the tokenizer, base weights and Pascal's selected fine-tune. It passed {report['passed']}/{report['total']} chat checks when loaded on its own. The transcripts and the upstream Qwen license are attached.
"""
Path("release.md").write_text(notes)
