"""
╔══════════════════════════════════════════════════════════════════╗
║  STAGE 2: EMBEDDINGS — How do tokens become rich vectors?        ║
║  Run: python stages/02_embeddings.py                             ║
╚══════════════════════════════════════════════════════════════════╝

After tokenization, we have integers. But integers are bad inputs:
  - '5' is not "closer" to '4' than to '1' in any meaningful way
  - The model needs richer representations

SOLUTION: Embeddings
  Each token → a dense vector of floats (e.g., 64 numbers)
  These vectors are LEARNED — the model figures out good ones!

Also: we need POSITIONAL EMBEDDINGS
  The model sees tokens as a set, not a sequence.
  We add a position signal: "this token is at position 0", "position 1", etc.
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

print("=" * 60)
print("STAGE 2: EMBEDDINGS")
print("=" * 60)

# ── Configuration ─────────────────────────────────────────────────────────────
VOCAB_SIZE  = 65   # ~65 unique chars in Shakespeare
N_EMBD      = 16   # embedding dimension (tiny for illustration; we use 64 in training)
BLOCK_SIZE  = 8    # max context length (tokens)
BATCH_SIZE  = 4    # number of sequences processed simultaneously

# ── Part 1: Token Embeddings ──────────────────────────────────────────────────
# An embedding table is just a big lookup table:
#   shape: [vocab_size, n_embd]
#   Each row = the learned vector for one token

token_embedding_table = nn.Embedding(VOCAB_SIZE, N_EMBD)

print(f"\n📐 Token Embedding Table shape: {tuple(token_embedding_table.weight.shape)}")
print(f"   Meaning: {VOCAB_SIZE} tokens, each represented as {N_EMBD} floats")

# Example: look up embeddings for 5 tokens
sample_tokens = torch.tensor([0, 5, 12, 30, 64])  # some token IDs
embeddings = token_embedding_table(sample_tokens)
print(f"\n   Token IDs:     {sample_tokens.tolist()}")
print(f"   Embeddings shape: {tuple(embeddings.shape)}  (5 tokens × {N_EMBD} dims)")
print(f"   Token 0 vector: {embeddings[0].tolist()[:6]}... (first 6 of {N_EMBD})")

# ── Part 2: Positional Embeddings ─────────────────────────────────────────────
# PROBLEM: Attention is "position-blind" by default.
#   The model doesn't know if a token is first, last, or middle.
# SOLUTION: Add a learned positional embedding to each token.

position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)

print(f"\n📍 Positional Embedding Table shape: {tuple(position_embedding_table.weight.shape)}")
print(f"   Meaning: {BLOCK_SIZE} positions, each gets a {N_EMBD}-dim vector")

# ── Part 3: Combining them ─────────────────────────────────────────────────────
# Final input to the transformer = token_embedding + positional_embedding
# Both have shape [T, N_EMBD] — they simply add together!

print("\n🔗 Forward pass example:")

# Simulate a batch of token sequences
# Shape: [B, T] = [batch_size, sequence_length]
B, T = BATCH_SIZE, BLOCK_SIZE
token_ids = torch.randint(0, VOCAB_SIZE, (B, T))
print(f"   Input token_ids shape:  {tuple(token_ids.shape)}  (batch × seq_len)")

# Get token embeddings: [B, T, N_EMBD]
tok_emb = token_embedding_table(token_ids)

# Get position embeddings: [T, N_EMBD] → broadcast over batch
positions = torch.arange(T)       # [0, 1, 2, ..., T-1]
pos_emb   = position_embedding_table(positions)  # [T, N_EMBD]

# Add together (broadcasting handles the batch dimension)
x = tok_emb + pos_emb             # [B, T, N_EMBD]
print(f"   Token embeddings shape: {tuple(tok_emb.shape)}")
print(f"   Pos   embeddings shape: {tuple(pos_emb.shape)}  (broadcast over batch)")
print(f"   Combined (x) shape:     {tuple(x.shape)}")
print(f"\n   x is what flows into the Transformer blocks!")

# ── Part 4: Why not one-hot encoding? ─────────────────────────────────────────
print("\n" + "─" * 60)
print("💡 WHY NOT ONE-HOT ENCODING?")
print("─" * 60)
one_hot_size = VOCAB_SIZE            # e.g. 65
embedding_size = N_EMBD             # e.g. 16
print(f"   One-hot: {one_hot_size} floats per token — sparse, no learned structure")
print(f"   Embedding: {embedding_size} floats per token — dense, learned geometry")
print(f"   Savings: {one_hot_size / embedding_size:.1f}× smaller + semantically rich")
print(f"\n   Embeddings learn things like:")
print(f"   • Punctuation tokens cluster together")
print(f"   • Vowels cluster together")
print(f"   • Rare chars cluster far from common ones")

print(f"\n✅ Stage 2 complete! Next: python stages/03_attention.py")
