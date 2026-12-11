"""Chat with Pascal's general-purpose language model."""
import argparse
from model_runtime import SYSTEM, generate, load_chat, make_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", help="base model ID or local model directory")
    group.add_argument("--adapter", help="local Pascal LoRA adapter directory")
    parser.add_argument("--prompt", help="answer once and exit")
    args = parser.parse_args()
    model, tokenizer, name = load_chat(args.model, args.adapter)
    system = {"role": "system", "content": SYSTEM}
    history = [system]
    if args.prompt is None:
        print(f"Pascal is ready ({name}). Commands: /reset, /quit")
    while True:
        try:
            message = args.prompt if args.prompt is not None else input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message == "/quit":
            break
        if message == "/reset":
            history = [system]
        elif message.strip():
            user = {"role": "user", "content": message}
            try:
                answer = generate(model, tokenizer, history + [user])
            except ValueError as exc:
                print(exc)
            else:
                print("Pascal:", answer)
                history.extend((user, {"role": "assistant", "content": answer}))
                history = [system] + history[1:][-20:]
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
