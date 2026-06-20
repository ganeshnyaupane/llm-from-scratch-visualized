"""
train.py — Train the Mini GPT Language Model on Shakespeare
=============================================================
Run: python train.py

What this script does:
  1. Downloads Shakespeare text (~1MB) if not present
  2. Tokenizes it into character IDs
  3. Splits into train (90%) and validation (10%)
  4. Trains a GPT model with AdamW optimizer
  5. Prints loss every 500 steps
  6. Saves checkpoint to checkpoints/model.pt

Expected training time: ~2-5 min on CPU
Expected final loss: train ~1.5, val ~1.7
"""

import os
import math
import time
import urllib.request
import torch
import torch.nn.functional as F

from model import GPTLanguageModel, count_parameters

# ──────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETERS — feel free to experiment!
# ──────────────────────────────────────────────────────────────────────────────
BATCH_SIZE    = 32     # How many independent sequences per batch
BLOCK_SIZE    = 64     # Maximum context length (tokens)
N_EMBD        = 64     # Embedding dimension
N_HEAD        = 4      # Attention heads
N_LAYER       = 4      # Transformer blocks
DROPOUT       = 0.0    # No dropout for this small model
LEARNING_RATE = 3e-4   # AdamW learning rate
MAX_ITERS     = 3000   # Training steps
EVAL_INTERVAL = 300    # Print loss every N steps
EVAL_ITERS    = 50     # Average loss over N batches for stability
CHECKPOINT_DIR = "checkpoints"

# Use MPS (Apple Silicon) if available, else CPU
device = (
    "mps"   if torch.backends.mps.is_available() else
    "cuda"  if torch.cuda.is_available() else
    "cpu"
)

print("=" * 60)
print("  MINI GPT — TRAINING")
print("=" * 60)
print(f"\n📱 Device: {device}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: Load training data
# ──────────────────────────────────────────────────────────────────────────────
DATA_PATH = "data/shakespeare.txt"
DATA_URL  = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if not os.path.exists(DATA_PATH):
    print(f"\n📥 Downloading Shakespeare dataset...")
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print(f"   Saved to {DATA_PATH}")
else:
    print(f"\n📖 Using existing dataset: {DATA_PATH}")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

print(f"   Dataset size: {len(text):,} characters")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 2: Tokenization
# ──────────────────────────────────────────────────────────────────────────────
chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

print(f"   Vocabulary size: {vocab_size} unique characters")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3: Train / Validation split
# ──────────────────────────────────────────────────────────────────────────────
data  = torch.tensor(encode(text), dtype=torch.long)
n     = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

print(f"   Train tokens: {len(train_data):,}  |  Val tokens: {len(val_data):,}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 4: Batch sampling
# ──────────────────────────────────────────────────────────────────────────────
def get_batch(split: str):
    """
    Sample a batch of (input, target) sequences.
    
    For each sequence of length BLOCK_SIZE+1:
      - x = tokens[0..T-1]   (input)
      - y = tokens[1..T]     (target — shifted by 1!)
    
    This is the "next token prediction" training objective.
    The model sees x and must predict y.
    """
    data_ = train_data if split == "train" else val_data
    ix = torch.randint(len(data_) - BLOCK_SIZE, (BATCH_SIZE,))
    x  = torch.stack([data_[i:i+BLOCK_SIZE]   for i in ix])
    y  = torch.stack([data_[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(device), y.to(device)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 5: Build model
# ──────────────────────────────────────────────────────────────────────────────
torch.manual_seed(1337)

model = GPTLanguageModel(
    vocab_size  = vocab_size,
    n_embd      = N_EMBD,
    block_size  = BLOCK_SIZE,
    n_layer     = N_LAYER,
    n_head      = N_HEAD,
    dropout     = DROPOUT,
).to(device)

total_params = count_parameters(model)
print(f"\n🧠 Model: {total_params:,} parameters  ({total_params/1e6:.2f}M)")
print(f"   Config: {N_LAYER} layers × {N_HEAD} heads × {N_EMBD} dims, ctx={BLOCK_SIZE}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 6: Optimizer
# ──────────────────────────────────────────────────────────────────────────────
# AdamW = Adam with decoupled weight decay. Standard for transformers.
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 7: Loss estimation
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def estimate_loss():
    """
    Average loss over multiple batches.
    More stable than single-batch loss (which is noisy).
    """
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ──────────────────────────────────────────────────────────────────────────────
# STEP 8: Training loop
# ──────────────────────────────────────────────────────────────────────────────
print(f"\n🚀 Training for {MAX_ITERS} iterations...")
print(f"   (Initial loss should be ≈ {math.log(vocab_size):.2f} = ln({vocab_size}))")
print("─" * 60)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
t0 = time.time()

for iter_num in range(MAX_ITERS + 1):

    # Evaluate periodically
    if iter_num % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        elapsed = time.time() - t0
        print(
            f"  step {iter_num:4d} | "
            f"train loss: {losses['train']:.4f} | "
            f"val loss: {losses['val']:.4f} | "
            f"time: {elapsed:.1f}s"
        )

    if iter_num == MAX_ITERS:
        break

    # Sample a batch
    xb, yb = get_batch("train")

    # Forward + backward
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)  # Clear old gradients
    loss.backward()                         # Compute new gradients
    optimizer.step()                        # Update weights

# ──────────────────────────────────────────────────────────────────────────────
# STEP 9: Save checkpoint
# ──────────────────────────────────────────────────────────────────────────────
checkpoint = {
    "model_state": model.state_dict(),
    "vocab_size":  vocab_size,
    "stoi":        stoi,
    "itos":        itos,
    "config": {
        "n_embd":      N_EMBD,
        "block_size":  BLOCK_SIZE,
        "n_layer":     N_LAYER,
        "n_head":      N_HEAD,
        "dropout":     DROPOUT,
    },
}
checkpoint_path = os.path.join(CHECKPOINT_DIR, "model.pt")
torch.save(checkpoint, checkpoint_path)
print(f"\n💾 Checkpoint saved → {checkpoint_path}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 10: Quick generation sample
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SAMPLE OUTPUT (200 chars):")
print("=" * 60)

model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)  # start with token 0
generated = model.generate(context, max_new_tokens=200, temperature=0.8)
print(decode(generated[0].tolist()))

print("\n" + "=" * 60)
print("✅ Training complete!")
print(f"   Run  python generate.py  to generate more text.")
print("=" * 60)
