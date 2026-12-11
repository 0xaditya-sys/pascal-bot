"""Exercise the packaged model through llama.cpp's local chat endpoint."""
import argparse
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

URL = "http://127.0.0.1:8787"


def ask(history):
    payload = dict(messages=history, temperature=0, max_tokens=120, seed=41)
    request = Request(URL + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=200) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def main(path):
    for _ in range(90):
        try:
            with urlopen(URL + "/health", timeout=5) as response:
                if response.status == 200:
                    break
        except (HTTPError, URLError):
            time.sleep(2)
    else:
        raise RuntimeError("The local GGUF server did not become ready.")
    cases = [
        ("carry context", ["Our team mascot is a lizard called Zippy. Reply OK.",
                           "What was the mascot's name? Answer with only its name."], r"^Zippy[.!]?$"),
        ("arithmetic", ["There are six trays with eight rolls per tray. I remove five rolls. How many remain?"],
         r"\b43\b"),
        ("writing", ["Write a friendly two-sentence invitation to a Saturday picnic. Mention bringing water."],
         r"(?=.*saturday)(?=.*water)"),
        ("explanation", ["Why does a shadow change length during the day? Explain it to a tenth grader."],
         r"sun"),
    ]
    results = []
    for name, prompts, check in cases:
        history = [{"role": "system", "content": "You are Pascal, a helpful conversational assistant."}]
        for prompt in prompts:
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": ask(history)})
        passed = bool(re.search(check, history[-1]["content"], re.I | re.S))
        results.append(dict(task=name, passed=passed, conversation=history))
    Path(path).write_text(json.dumps(results, indent=2) + "\n")
    if any(not msg["content"] for case in results for msg in case["conversation"]):
        raise ValueError("The model returned an empty message.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    main(parser.parse_args().output)
