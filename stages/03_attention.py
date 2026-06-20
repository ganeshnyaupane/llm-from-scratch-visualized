"""
╔══════════════════════════════════════════════════════════════════╗
║  STAGE 3: SELF-ATTENTION — The core "magic" of transformers      ║
║  Run: python stages/03_attention.py                              ║
╚══════════════════════════════════════════════════════════════════╝

THIS IS THE MOST IMPORTANT CONCEPT IN ALL OF LLM RESEARCH.

The big idea:
  Every token "looks at" every other token and decides how much
  to "attend to" (borrow information from) each one.

Example — predicting the next word in:
  "The bank by the river..."
  
  When processing "bank", the model looks at "river" and thinks:
  "Ah, 'river' is nearby → this 'bank' is probably a riverbank,
  not a financial bank." That's attention at work!

MATH SUMMARY:
  Q = X @ W_Q    (What am I looking for?)
  K = X @ W_K    (What do I contain?)
  V = X @ W_V    (What will I share if attended to?)
  
  Attention = softmax(Q @ K.T / sqrt(d_k)) @ V
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)

print("=" * 60)
print("STAGE 3: SELF-ATTENTION")
print("=" * 60)

# ── Config ────────────────────────────────────────────────────────────────────
B, T, C = 2, 8, 16   # batch=2, seq_len=8, embedding_dim=16
HEAD_SIZE = 8         # size of each attention head output

# Fake input: imagine these are token embeddings after Stage 2
x = torch.randn(B, T, C)
print(f"\n📥 Input x shape: {tuple(x.shape)}  (batch × seq_len × embd_dim)")

# ── Step 1: Q, K, V projections ───────────────────────────────────────────────
# Each token projects itself into 3 different "views":
#   Q (Query): "What information am I looking for?"
#   K (Key):   "What information do I hold?"
#   V (Value): "What will I actually share?"

key   = nn.Linear(C, HEAD_SIZE, bias=False)   # W_K
query = nn.Linear(C, HEAD_SIZE, bias=False)   # W_Q
value = nn.Linear(C, HEAD_SIZE, bias=False)   # W_V

k = key(x)    # [B, T, HEAD_SIZE]  — all tokens' keys
q = query(x)  # [B, T, HEAD_SIZE]  — all tokens' queries
v = value(x)  # [B, T, HEAD_SIZE]  — all tokens' values

print(f"\n🔑 K (keys)   shape: {tuple(k.shape)}")
print(f"   Q (queries) shape: {tuple(q.shape)}")
print(f"   V (values)  shape: {tuple(v.shape)}")

# ── Step 2: Compute attention scores ─────────────────────────────────────────
# For each token, compute how much it "matches" every other token.
# Q @ K.T  →  [B, T, T]  (each token vs every other token)

wei = q @ k.transpose(-2, -1)   # [B, T, T]
print(f"\n📊 Raw attention weights (wei) shape: {tuple(wei.shape)}  (T×T matrix!)")
print(f"   wei[0, 0] = {wei[0, 0].tolist()[:4]}...  (token 0 vs all tokens)")

# Scale by 1/sqrt(d_k) to prevent softmax from saturating
# (Without this, gradients vanish — the math reason is subtle but important)
wei = wei / math.sqrt(HEAD_SIZE)

# ── Step 3: Causal Mask — prevent looking at FUTURE tokens ───────────────────
# CRITICAL: During training (and inference), token at position i
# must NOT be able to see tokens at positions i+1, i+2, ...
# (Otherwise the model just "cheats" by looking at the answer!)
#
# We do this by setting future positions to -infinity BEFORE softmax.
# softmax(-inf) = 0, so those positions get zero attention weight.

tril = torch.tril(torch.ones(T, T))   # lower triangular matrix of 1s
wei = wei.masked_fill(tril == 0, float('-inf'))

print(f"\n🔒 After causal mask (future = -inf):")
print(f"   wei[0, 0] = {[round(v, 1) for v in wei[0, 0].tolist()[:4]]}...  (token 0 can only see itself)")
print(f"   wei[0, 3] = {[round(v, 1) for v in wei[0, 3].tolist()[:5]]}...  (token 3 can see tokens 0-3)")

# ── Step 4: Softmax → probabilities ──────────────────────────────────────────
wei = F.softmax(wei, dim=-1)   # [B, T, T], rows sum to 1

print(f"\n✅ After softmax (rows sum to 1):")
print(f"   wei[0, 3] = {[round(v, 3) for v in wei[0, 3].tolist()[:5]]}...  sum={wei[0,3].sum():.1f}")
print(f"   wei[0, 7] = {[round(v, 3) for v in wei[0, 7].tolist()]}  sum={wei[0,7].sum():.1f}")

# ── Step 5: Weighted sum of values ───────────────────────────────────────────
# For each token, take a weighted average of all VALUE vectors.
# High attention weight → borrow more from that token.

out = wei @ v   # [B, T, T] @ [B, T, HEAD_SIZE] → [B, T, HEAD_SIZE]
print(f"\n📤 Output shape: {tuple(out.shape)}  (same seq_len, HEAD_SIZE per token)")
print(f"   Each token's output = weighted mix of all (past) tokens' values")

# ── Step 6: Multi-Head Attention ──────────────────────────────────────────────
print("\n" + "─" * 60)
print("💡 MULTI-HEAD ATTENTION")
print("─" * 60)
print(f"   Instead of 1 head, we run N_HEAD parallel heads.")
print(f"   Each head learns DIFFERENT aspects to attend to:")
print(f"     Head 1 might focus on: grammar relationships")
print(f"     Head 2 might focus on: semantic meaning")
print(f"     Head 3 might focus on: positional patterns")
print(f"   Then concatenate all head outputs → project back to C dims.")
print(f"\n   In our model: 4 heads × {HEAD_SIZE} dims = {4*HEAD_SIZE} total  (= C={C}... wait, C=16✓)")

print("\n" + "─" * 60)
print("💡 INTUITION RECAP:")
print("─" * 60)
print("""
   Imagine each token writes two sticky notes:
     📋 KEY:   "I contain info about: [X, Y, Z]"
     🔍 QUERY: "I'm looking for info about: [A, B, C]"
   
   The dot product Q·K measures how well a query matches a key.
   High score → strong attention → borrow that token's VALUE.
   
   Causal mask ensures we never cheat by looking at future tokens.
""")
print("✅ Stage 3 complete! Next: python stages/04_transformer.py")
