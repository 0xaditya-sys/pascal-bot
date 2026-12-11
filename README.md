# Pascal Bot

Pascal is a small GPT-style chatbot built in Python with LittleGrad. The repository contains a trained checkpoint, the original dialogue data, the training code, and an interactive terminal chat. It runs locally on a CPU. It reads the preceding conversation and generates an answer one token at a time.

## Talk to the model

Install Python 3.10 or newer, Git, and a C compiler for LittleGrad. On Windows, use the Microsoft C++ Build Tools with the Desktop development with C++ workload. From this project's folder, run:

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS or Linux. Then:

```sh
python -m pip install -r requirements.txt
python pascal.py chat
```

The first command installs the pinned LittleGrad revision. The second loads the included pascal.npz checkpoint. Training and chat run offline once dependencies have been installed. In chat, use `/reset` to forget the conversation or `/quit` to leave. Try asking “what is a loop” followed by “give me an example”. For a single question:

```sh
python pascal.py chat --prompt "what is gravity"
```

## What you are running

| Part | Pascal's implementation |
|---|---|
| Model | Two decoder-only Transformer blocks, four causal attention heads per block, width 40, feed-forward width 120. |
| Input | Lowercased words and punctuation, separate user and assistant markers, learned role embeddings and positions within each turn. Vocabulary is learned from the dialogue corpus. |
| Context | Up to 96 tokens. Chat keeps the newest complete turns that fit, reserves space for a reply, and shortens an oversized user message. |
| Learning | Starts from random weights. AdamW updates the model to predict the assistant's next token, including the end of its turn. User prompts and padding are excluded from the loss. |
| Generation | Greedy by default. Add `--temperature 0.5` to sample. The model emits tokens from learned weights. |
| Checkpoint | One compressed NumPy file stores the configuration, vocabulary and trained weights. The file uses float16 storage and loads into LittleGrad's CPU float64 backend. |

The shipped checkpoint has 66,687 learned parameters. It trained for 2,200 steps on 535 original dialogue examples and four randomized variants per example.

This checkpoint is a learning project. Its training conversations cover a small set of science and coding topics, a few follow-up questions, and short name and word recall. It often reproduces phrasing from training. An unfamiliar name can become an unknown token, and a new subject can produce nonsense. Conversation memory lasts for the current session and context window.

## Train on your own examples

Each line of a UTF-8 JSON Lines file is one dialogue. Strings alternate between the user and assistant, ending with an assistant answer. The last reply supplies the training target. Include shorter conversations separately if you want to train their earlier replies too.

```json
["What is a compiler?", "A compiler translates a program into another form."]
["What is a compiler?", "A compiler translates a program into another form.", "Give an example.", "A C compiler can translate C source into machine code."]
```

Save your lines as extra.jsonl. This command trains fresh weights on the included data plus your examples. It writes a separate checkpoint.

```sh
python pascal.py train --data extra.jsonl --weights my-pascal.npz
python pascal.py chat --weights my-pascal.npz
```

topics.json and dialogues.py define the original data. Training includes reproducible variations in wording and replaces a small fraction of user words with an unknown token. The default seed is 19. If NumPy starts many CPU threads and runs slowly on these small matrices, set OPENBLAS_NUM_THREADS to 1 before training.

## Evaluate

```sh
python -m unittest -v
python pascal.py eval
```

The shipped model matched 10 of 12 held-out reference replies. It answered a rephrased gravity question correctly and recalled a name from the preceding turn. It gave an unrelated answer about the sky when asked about a variable.

The evaluation checks entire generated replies on independently worded prompts, including follow-ups with supplied conversation history. It compares words and punctuation without case sensitivity. It tests the topics this model was taught. It does not measure general reasoning or knowledge.

## Open-ended conversation with pretrained weights

For broader conversations, open_chat.py runs the publicly available HuggingFaceTB/SmolLM2-135M-Instruct model with Pascal's chat interface. This is a separate pretrained model. It uses Hugging Face Transformers and PyTorch. The original LittleGrad model and its training results are described above.

```sh
python -m pip install -r requirements-open-chat.txt
python open_chat.py
```

The first launch downloads the pretrained weights and tokenizer. You can also pass `--model path/to/local/model` for a local copy. The chat keeps recent complete turns, and `/reset` clears the history. The upstream model card describes the training, license and limitations. [SmolLM2-135M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

LittleGrad development lives in its own repository. [LittleGrad framework](https://github.com/0xaditya-sys/deep-learning-framework-dlf-final-version-)
