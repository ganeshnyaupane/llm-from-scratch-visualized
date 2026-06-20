"""
╔══════════════════════════════════════════════════════════════════╗
║  STAGE 4: TRANSFORMER BLOCK — Stacking it all together           ║
║  Run: python stages/04_transformer.py                            ║
╚══════════════════════════════════════════════════════════════════╝

A Transformer Block combines two sub-layers:
  1. Multi-Head Self-Attention  (communication between tokens)
  2. Feed-Forward Network       (per-token computation / "thinking")

Each sub-layer is wrapped with:
  - LayerNorm  (stabilizes training)
  - Residual connection  (prevents vanishing gradients)

The full GPT model = stack N of these blocks.
GPT-2 small: 12 blocks. Our mini model: 4 blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)

print("=" * 60)
print("STAGE 4: TRANSFORMER BLOCK")
print("=" * 60)

# ── Config ────────────────────────────────────────────────────────────────────
N_EMBD     = 32   # embedding dimension
N_HEAD     = 4    # number of attention heads
BLOCK_SIZE = 8    # context length
DROPOUT    = 0.0  # dropout rate

# ── Building Block 1: Single Attention Head ───────────────────────────────────

class Head(nn.Module):
    """One head of self-attention."""
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        # tril is not a parameter — register as buffer (not updated by optimizer)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # [B, T, head_size]
        q = self.query(x)  # [B, T, head_size]
        v = self.value(x)  # [B, T, head_size]
        # Compute attention scores
        wei = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])  # [B, T, T]
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        # Weighted sum of values
        return wei @ v   # [B, T, head_size]


# ── Building Block 2: Multi-Head Attention ────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """N_HEAD parallel attention heads, outputs concatenated & projected."""
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(N_EMBD, N_EMBD)  # projection back to C dims
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        # Run all heads in parallel, concatenate along last dim
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # [B, T, C]
        return self.dropout(self.proj(out))


# ── Building Block 3: Feed-Forward Network ────────────────────────────────────

class FeedForward(nn.Module):
    """Per-token MLP: expand → ReLU → contract.
    
    After attention (tokens communicate), each token "thinks" independently.
    The 4x expansion factor is standard — gives the model computation capacity.
    """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # expand
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),   # contract
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)


# ── Building Block 4: Full Transformer Block ──────────────────────────────────

class Block(nn.Module):
    """One complete Transformer block.
    
    Architecture:
      x → LayerNorm → MultiHeadAttention → +residual → x
      x → LayerNorm → FeedForward        → +residual → x
    
    Residual connections: output = x + sublayer(x)
    This lets gradients flow directly to early layers during backprop.
    Pre-norm (norm BEFORE sublayer) is standard in modern GPTs.
    """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)  # self-attention
        self.ffwd = FeedForward(n_embd)                    # feed-forward
        self.ln1  = nn.LayerNorm(n_embd)                   # norm before attention
        self.ln2  = nn.LayerNorm(n_embd)                   # norm before FFN

    def forward(self, x):
        x = x + self.sa(self.ln1(x))    # attention with residual
        x = x + self.ffwd(self.ln2(x))  # FFN with residual
        return x


# ── Demo: run a forward pass ──────────────────────────────────────────────────

B, T = 2, BLOCK_SIZE
x = torch.randn(B, T, N_EMBD)

block = Block(N_EMBD, N_HEAD)

print(f"\n📥 Input  shape: {tuple(x.shape)}")
out = block(x)
print(f"📤 Output shape: {tuple(out.shape)}  (same shape — blocks are residual!)")

# Count parameters in one block
params = sum(p.numel() for p in block.parameters())
print(f"\n🔢 Parameters in one Block: {params:,}")
print(f"   (4 blocks → ~{4*params:,} params just for transformer layers)")

# ── Architecture summary ──────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("💡 FULL GPT ARCHITECTURE:")
print("─" * 60)
print("""
  Input tokens  [B, T]
       ↓  token embedding + positional embedding
  x    [B, T, C]
       ↓
  ┌─────────────────────────────┐
  │  Block 1                    │   ← Layer Norm
  │    Multi-Head Attention      │   ← Q,K,V projections + softmax
  │    + Residual                │   ← x = x + attn(ln(x))
  │    Feed-Forward Network      │   ← 2-layer MLP per token
  │    + Residual                │   ← x = x + ffn(ln(x))
  └─────────────────────────────┘
       ↓   (repeat N_LAYER times)
  ┌─────────────────────────────┐
  │  Block N                    │
  └─────────────────────────────┘
       ↓  Final LayerNorm
  x    [B, T, C]
       ↓  Linear head [C → vocab_size]
  logits [B, T, vocab_size]   ← raw scores for each token
       ↓  softmax → sample next token
""")

print("✅ Stage 4 complete! Now open train.py and generate.py to train the full model.")
print("   Run: python train.py")
