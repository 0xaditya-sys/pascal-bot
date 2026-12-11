"""Original small dialogue corpus. The evaluation prompts are excluded from training."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = "maya ravi ava sam leo mia zara tara ben ivy om jay".split()
OBJECTS = "moon apple kite book frog cloud drum train leaf star".split()
# Same subjects, independently worded prompts. Answers point to the exact reference.
PROBES = [
    ("good morning pascal", 0), ("what do i call you", 1),
    ("thanks for the help", 3), ("can you explain what a neural network is", 12),
    ("explain what tokens are", 13), ("how does attention help a model", 14),
    ("tell me what a loop does", 18), ("what does a variable mean in coding", 17),
    ("can you explain gravity to me", 24), ("how do plants use sunlight", 25),
    ("why does a puddle dry up", 27), ("how do i study a difficult lesson", 31),
]


def examples():
    topics = json.loads((ROOT / "topics.json").read_text(encoding="utf-8"))
    train = []
    for prompts, answer in topics:
        for prompt in prompts.split("|"):
            train.append([prompt, answer])
            train.append(["hi", topics[0][1], prompt, answer])
    for item in NAMES:
        for start in ("my name is", "please call me", "i am"):
            initial = f"{start} {item}"
            train.extend([[initial, f"Hello, {item}!"],
                          [initial, f"Hello, {item}!", "what is my name", f"Your name is {item}."],
                          [initial, f"Hello, {item}!", "what did i say my name was", f"Your name is {item}."]])
    for item in OBJECTS:
        for prompt in ("remember this word", "keep this word in mind"):
            first = f"{prompt} {item}"
            train.extend([[first, "I will remember it."],
                          [first, "I will remember it.", "what was the word", f"The word was {item}."],
                          [first, "I will remember it.", "repeat my word", f"The word was {item}."]])
    for concept, example in [
        ("loop", "A loop can print each name in a list."),
        ("variable", "For example, score can hold the number ten."),
        ("function", "A function can take two numbers and return their sum."),
        ("gravity", "Drop a ball and gravity pulls it toward Earth."),
        ("friction", "Friction helps your shoes grip the floor."),
    ]:
        for prompts, answer in topics:
            if f"what is a {concept}" in prompts.split("|") or f"what is {concept}" in prompts.split("|"):
                for question in prompts.split("|"):
                    for followup in ("give me an example", "show me an example", "for example"):
                        train.append([question, answer, followup, example])
    tests = [([prompt], topics[index][1]) for prompt, index in PROBES]
    tests += [([f"my name is {name}", f"Hello, {name}!", "can you remember my name"], f"Your name is {name}.")
              for name in ("maya", "sam", "zara", "ravi")]
    tests += [([f"remember this word {obj}", "I will remember it.", "what word did i say"], f"The word was {obj}.")
              for obj in ("moon", "kite", "star", "frog")]
    return train, tests
