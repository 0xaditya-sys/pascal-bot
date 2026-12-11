"""Optional open-ended chat using an existing instruction-tuned language model."""
import argparse


def make_input(tokenizer, history, context, reserve):
    messages = list(history)
    while True:
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             return_tensors="pt")
        if ids.shape[-1] + reserve <= context:
            return ids
        if len(messages) < 4:
            raise ValueError("Message is too long. Shorten it or start a new chat.")
        del messages[1:3]  # Keep the system message and complete recent turns.


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct",
                        help="model ID or a local copy of this checkpoint")
    parser.add_argument("--prompt", help="answer once and exit")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, use_safetensors=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    system = {"role": "system", "content": "You are Pascal, a helpful conversational assistant. Give clear, concise answers."}
    history = [system]
    if args.prompt is None:
        print("Pascal (SmolLM2) is ready. Commands: /reset, /quit")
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
                ids = make_input(tok, history + [user], model.config.max_position_embeddings, 128).to(device)
            except ValueError as exc:
                print(exc)
            else:
                with torch.inference_mode():
                    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                            do_sample=False, max_new_tokens=128,
                                            pad_token_id=tok.eos_token_id)
                answer = tok.decode(output[0, ids.shape[-1]:], skip_special_tokens=True).strip()
                print("Pascal:", answer)
                history.extend((user, {"role": "assistant", "content": answer}))
                history = [system] + history[1:][-20:]
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
