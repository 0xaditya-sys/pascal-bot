# Pascal Bot

Pascal has a general chat mode based on Qwen2.5-1.5B-Instruct and a small educational model trained from scratch with LittleGrad. Start with general chat for open-ended questions, writing, and follow-ups.

## Model release format

Every Pascal model release should provide a standalone model file containing the selected weights and tokenizer, with a chat test that loads that file by itself. For files above GitHub's release-asset limit, the 9B packaging workflow also publishes permanent parts and a Windows downloader that assembles and verifies the same GGUF. Adapter-only files are training experiments.

## Download and chat

[Download standalone Pascal 9B (6.88 GB)](https://github.com/0xaditya-sys/pascal-bot/releases/tag/pascal-9b-v2). The release includes a direct GGUF download and a permanent Windows downloader. Open the downloaded file with `llama-server -m Pascal-9B.gguf --reasoning off -c 2048`. The standalone model passed 17 of 20 chat checks.

[Download Pascal-1.5B-Q8_0.gguf (1.65 GB)](https://github.com/0xaditya-sys/pascal-bot/releases/download/pascal-1.5b-v1/Pascal-1.5B-Q8_0.gguf). This file combines the trained Pascal adapter with its Qwen base and stores the weights in 8-bit form. You can run it offline on a CPU.

Install llama.cpp. On Windows run `winget install llama.cpp`, then open a new terminal in the folder containing the downloaded model. Start the local chat server:

```sh
llama-server -m Pascal-1.5B-Q8_0.gguf -c 4096
```

Open **http://localhost:8080** in your browser and leave the terminal running while you chat.

The original model passed 5 of 10 held-out checks. The fine-tuned model passed 8. It remembered a name across turns and followed a JSON-only instruction; it also misread the number of items in a Python list question. The released GGUF answered four additional prompts covering recall, arithmetic, writing, and a science explanation. [Release, checksums, evaluation and generated replies](https://github.com/0xaditya-sys/pascal-bot/releases/tag/pascal-1.5b-v1)

## General chat in Python

Use Python 3.11 in a virtual environment. From the repository folder:

```sh
python -m pip install -r requirements-open-chat.txt
python open_chat.py
```

The first launch downloads the public base weights from Hugging Face. Later sessions use the local cache. CPU inference uses float32 and needs roughly 6 GB for base weights alone, plus memory for the runtime and conversation. CUDA inference uses reduced precision. Type `/reset` to clear the conversation or `/quit` to exit.

## Pascal fine-tuning

`finetune.py` trains low-rank adapters on the attention layers of the pretrained model. It uses original short dialogues about everyday requests, explanations, writing, numerical reasoning and follow-ups. The training objective scores assistant replies only. It tests both the base and the reloaded adapter on the same held-out conversations, using each model's own earlier replies as context during generation.

```sh
python finetune.py --data training/conversations.jsonl --output my-adapter
python open_chat.py --adapter my-adapter
```

The training workflow publishes a compact adapter and `evaluation.json` to `models/pascal-1.5b/` after a successful run. That report includes all prompts, actual replies, rough format/content checks and average reference-answer loss. General chat loads the shipped adapter if it preserves the base model's pass count and lowers reference loss. Otherwise it uses the original Qwen checkpoint. To compare explicitly, use `--model Qwen/Qwen2.5-1.5B-Instruct` or `--adapter models/pascal-1.5b`.

Ten short checks can catch obvious regressions; they provide limited evidence about general chat quality. The model may give incorrect answers. It has no live data access. Source model and license: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

## Run the original LittleGrad model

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


[LittleGrad framework repository](https://github.com/0xaditya-sys/deep-learning-framework-dlf-final-version-)
