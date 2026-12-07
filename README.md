# 🧠 llm-from-scratch-visualized

> **A practical, beginner-friendly guide to understanding how LLMs like ChatGPT actually work — by building one.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Architecture: Transformer](https://img.shields.io/badge/Architecture-Transformer-purple?style=flat-square)](https://arxiv.org/abs/1706.03762)

---

## 🎯 What is this?

A **from-scratch implementation** of a character-level GPT model trained on Shakespeare — built to teach how large language models work, not just use them.

You'll train a **real transformer model** in ~3 minutes on your laptop, then read the interactive visual guide that explains every concept in plain English.

**No deep math background needed.** Every concept is explained with analogies before formulas.

---

## 📸 Interactive Guide

Open `index.html` in your browser (via a local server — see below) to access:

| Feature | Description |
|---|---|
| 🔤 **Tokenizer demo** | Type anything — watch characters become token IDs in real time |
| 🔍 **Attention visualizer** | Click any word, see what it "attends to" with animated bars |
| 🏗️ **Architecture diagram** | Full SVG data-flow from input text → next character |
| 🔄 **Sequence diagram** | Step-by-step: one forward pass across 5 actors |
| 🎯 **Use-case diagram** | UML-style: what frontier LLMs can actually do |
| ⚡ **vs. Frontier models** | Scale tables comparing your model to Claude / GPT-4 |
| 💡 **FAQ accordions** | "Why is it smart?", "How are numbers assigned?", "What is MoE?" |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
# Python 3.10+ required
pip install -r requirements.txt
```

Or with `uv` (faster):
```bash
uv pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

This will:
- Download the Shakespeare dataset (~1MB, auto)
- Train for 3,000 steps (~3 minutes on Apple Silicon / CPU)
- Save a checkpoint to `checkpoints/model.pt`
- Print train + val loss as it goes

Expected output:
```
Step 0:    train loss 4.17, val loss 4.17
Step 500:  train loss 2.18, val loss 2.28
Step 1000: train loss 1.90, val loss 2.01
Step 3000: train loss 1.62, val loss 1.79
```

### 3. Generate text

```bash
python generate.py
```

With options:
```bash
python generate.py --prompt "HAMLET:" --length 300 --temp 0.7 --top_k 40
```

| Flag | Default | Effect |
|---|---|---|
| `--prompt` | `"\n"` | Starting text |
| `--length` | `200` | Tokens to generate |
| `--temp` | `1.0` | `<1` = focused, `>1` = creative |
| `--top_k` | `None` | Restrict to top-k next tokens |

### 4. View the interactive guide (with live model inference)

```bash
python server.py
```

Then open **http://127.0.0.1:8888** in your browser to interact with the visual guide **and** run live text generation, next-token probability inspection, and real attention weight visualization backed by `checkpoints/model.pt`.

*(For static preview only without PyTorch, you can still run `python -m http.server 8888 --bind 127.0.0.1`.)*

---

## 📁 Project Structure

```
mini_llm/
├── index.html          # Interactive visual learning guide + live playground
├── server.py           # Local HTTP server + JSON API for live model inference
├── model.py            # GPT architecture (Head, MultiHeadAttention, Block, GPTLanguageModel)
├── train.py            # Training loop with AdamW optimizer
├── generate.py         # Text generation with temperature + top-k sampling
├── requirements.txt    # PyTorch only
│
├── architecture/
│   └── index.html      # 9-layer Modern AI Development Architecture diagram
│
└── stages/             # Step-by-step educational scripts
    ├── 01_tokenizer.py     # Character vocab + encode/decode
    ├── 02_embeddings.py    # Token + positional embeddings
    ├── 03_attention.py     # Self-attention from scratch
    ├── 04_transformer.py   # Full transformer block
    ├── 05_bpe_tokenizer.py # Subword BPE tokenization from scratch
    ├── 06_sft_finetune.py  # Supervised Fine-Tuning (SFT) with loss masking
    └── 07_modern_llm.py    # Modern upgrades: RMSNorm, SwiGLU, and RoPE
```

Run any stage script independently to understand that component in isolation:
```bash
python stages/01_tokenizer.py
python stages/03_attention.py
```

---

## 🏗️ Architecture

```
Input Text: "HAMLET: To be..."
        ↓
① Tokenizer        — chars → integer IDs
        ↓
② Embeddings       — token embedding + positional embedding  [B, T, 64]
        ↓
③ Transformer × 4  — LayerNorm → Multi-Head Attention → Residual
                   — LayerNorm → Feed-Forward → Residual
        ↓
④ Final LayerNorm
        ↓
⑤ Linear Head      — 64 → 65 scores (one per character)
        ↓
⑥ Softmax → Sample → Next Character → (repeat)
```

### Hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| `N_EMBD` | 64 | Embedding dimension |
| `N_LAYER` | 4 | Transformer blocks |
| `N_HEAD` | 4 | Attention heads per block |
| `BLOCK_SIZE` | 64 | Context window (tokens) |
| `BATCH_SIZE` | 32 | Training batch size |
| `MAX_ITERS` | 3000 | Training steps |
| `LEARNING_RATE` | 3e-4 | AdamW optimizer |
| **Parameters** | **207,617** | Total trainable weights |

---

## 📊 How it compares to frontier models

| | **This model** | **Claude / GPT-4** |
|---|---|---|
| Parameters | 207K | ~500B |
| Training data | 1M chars | 15T tokens |
| Context window | 64 tokens | 200,000 tokens |
| Vocabulary | 65 chars | 100,000 sub-words |
| Training stages | Pre-training only | Pre-train + SFT + RLHF |
| Capabilities | Continues text | Follows instructions, reasons, codes |

**The key insight:** Your model and Claude share the exact same core architecture.
The differences are scale, data quality, and multi-stage training (SFT + RLHF).
Building the small version is the best way to understand the large one.

---

## 🧠 Concepts you'll understand after this

After training and reading the guide, you'll genuinely understand:

- ✅ **Tokenization** — how text becomes numbers (stoi/itos mapping)
- ✅ **Embeddings** — why tokens need 64-dimensional vectors, not just integers
- ✅ **Self-Attention** — Q·Kᵀ / √d → what this formula actually means
- ✅ **Causal masking** — why the model can't cheat by looking at future tokens
- ✅ **Multi-head attention** — why 4 heads in parallel beat 1 large head
- ✅ **Residual connections** — x = x + layer(x) and why this prevents vanishing gradients
- ✅ **LayerNorm** — when and why you normalize activations
- ✅ **Cross-entropy loss** — what "loss 1.62" means in practice
- ✅ **Temperature sampling** — the math behind creative vs. focused generation
- ✅ **3-stage training** — Pre-train → SFT → RLHF, and what each enables

---

## 📚 Attribution & Further Reading

This implementation is inspired by and based on:

- **"Attention is All You Need"** — Vaswani et al., 2017 · [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
  *The paper that introduced the transformer architecture*

- **nanoGPT** — Andrej Karpathy · [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)
  *The most influential pedagogical GPT implementation*

- **"Let's build GPT from scratch"** — Andrej Karpathy · [YouTube](https://www.youtube.com/watch?v=kCc8FmEb1nY)
  *2-hour video walkthrough — the best resource if you want to go deeper*

- **"The Illustrated Transformer"** — Jay Alammar · [jalammar.github.io](https://jalammar.github.io/illustrated-transformer/)
  *Best visual explanation of the attention mechanism*

---

## 📝 License

MIT — feel free to use, modify, and share. Attribution appreciated but not required.

---

*The model has 207,617 parameters. GPT-4 has an estimated 1,800,000,000,000. Same idea, different scale.*
