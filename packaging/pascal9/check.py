"""Run the same twenty conversations using only the exported GGUF."""
import json
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments/pascal9"
sys.path.insert(0, str(EXPERIMENT))
from tune import chat_tests, server

model, executable = sys.argv[1:]
cases = [case for name in ("checks.json", "review_checks.json")
         for case in json.loads((EXPERIMENT / name).read_text())]
training = json.loads(Path("selected/evaluation.json").read_text())
with server(executable, model):
    results = chat_tests(cases)
score = sum(case["passed"] for case in results)
reference = training[{"adapter": "tuned", "base": "base"}[training["recommendation"]]]
if len(reference) != len(results):
    raise ValueError("Training evaluation and packaging suite differ")
regressions = [i + 1 for i, (old, new) in enumerate(zip(reference, results)) if old["passed"] and not new["passed"]]
Path("standalone-evaluation.json").write_text(json.dumps(dict(passed=score, total=len(cases),
    regressions=regressions, conversations=results), indent=2) + "\n")
if regressions:
    raise ValueError(f"Standalone GGUF regressed on checks {regressions}")
print(f"Standalone model passed {score}/{len(cases)}")
