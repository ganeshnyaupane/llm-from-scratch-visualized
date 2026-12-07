"""
Mini GPT Language Model — model.py
====================================
The full character-level GPT architecture.
Based on: "Attention is All You Need" (Vaswani et al., 2017)
           and Andrej Karpathy's nanoGPT.

Architecture:
  Token + Positional Embeddings
       ↓
  N × Transformer Block (Attention + FFN + LayerNorm + Residuals)
       ↓
  Final LayerNorm
       ↓
  Linear head → logits (one score per vocab token)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """Single self-attention head."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        k = self.key(x)    # [B, T, head_size]
        q = self.query(x)  # [B, T, head_size]
        v = self.value(x)  # [B, T, head_size]

        # Scaled dot-product attention with causal mask
        wei = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)  # [B, T, T]
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        attn_weights = wei
        wei = self.dropout(wei)

        out = wei @ v  # [B, T, head_size]
        return (out, attn_weights) if return_attn else out


class MultiHeadAttention(nn.Module):
    """Multiple attention heads in parallel, outputs concatenated & projected."""

    def __init__(self, n_embd: int, num_heads: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.heads   = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)])
        self.proj    = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attn:
            results = [h(x, return_attn=True) for h in self.heads]
            out = torch.cat([r[0] for r in results], dim=-1)
            attns = torch.stack([r[1] for r in results], dim=1)  # [B, n_head, T, T]
            return self.dropout(self.proj(out)), attns
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Token-wise MLP: expand 4× with ReLU, then project back."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """One Transformer block: attention → FFN, each with LayerNorm + residual."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attn:
            sa_out, attn = self.sa(self.ln1(x), return_attn=True)
            x = x + sa_out
            x = x + self.ffwd(self.ln2(x))
            return x, attn
        x = x + self.sa(self.ln1(x))    # attention with residual
        x = x + self.ffwd(self.ln2(x))  # FFN with residual
        return x


class GPTLanguageModel(nn.Module):
    """
    Tiny GPT — character-level language model.

    Args:
        vocab_size:  Number of unique tokens (characters).
        n_embd:      Embedding dimension.
        block_size:  Maximum context length (tokens).
        n_layer:     Number of transformer blocks.
        n_head:      Number of attention heads per block.
        dropout:     Dropout probability.
    """

    def __init__(
        self,
        vocab_size:  int,
        n_embd:      int  = 64,
        block_size:  int  = 64,
        n_layer:     int  = 4,
        n_head:      int  = 4,
        dropout:     float = 0.0,
    ):
        super().__init__()
        self.block_size = block_size

        # Embeddings
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )

        # Final layer norm + language model head
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # Weight tying: token embedding and lm_head share weights
        # This improves performance and reduces parameters (used in GPT-2)
        self.token_embedding_table.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Xavier-style initialization for Linear and Embedding layers."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,               # [B, T] integer token ids
        targets: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """
        Forward pass.

        Returns:
            logits: [B, T, vocab_size]  — raw scores for each next token
            loss:   scalar cross-entropy loss (None if no targets given)
            attentions (optional): [B, n_layer, n_head, T, T] attention weights
        """
        B, T = idx.shape
        assert T <= self.block_size, f"Sequence length {T} > block_size {self.block_size}"

        # Token + positional embeddings
        tok_emb = self.token_embedding_table(idx)                         # [B, T, C]
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # [T, C]
        x = tok_emb + pos_emb                                             # [B, T, C]

        # Transformer blocks
        if return_attentions:
            layer_attns = []
            for block in self.blocks:
                x, attn = block(x, return_attn=True)
                layer_attns.append(attn)
            attentions = torch.stack(layer_attns, dim=1)  # [B, n_layer, n_head, T, T]
        else:
            x = self.blocks(x)    # [B, T, C]
        x = self.ln_f(x)      # [B, T, C]

        # Project to vocabulary
        logits = self.lm_head(x)   # [B, T, vocab_size]

        if targets is None:
            loss = None
        else:
            # Reshape for cross_entropy: expects [B*T, vocab_size] and [B*T]
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        if return_attentions:
            return logits, loss, attentions
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx:         torch.Tensor,   # [B, T] starting context
        max_new_tokens: int,
        temperature: float = 1.0,    # >1 = more random, <1 = more focused
        top_k:       int   = None,   # optional top-k sampling
    ) -> torch.Tensor:
        """
        Auto-regressively generate max_new_tokens new tokens.
        
        Temperature controls randomness:
          0.5 = more confident / repetitive
          1.0 = balanced
          1.5 = more creative / chaotic
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx[:, -self.block_size:]

            # Get predictions
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]   # [B, vocab_size] — last time step only

            # Apply temperature
            logits = logits / temperature

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Sample from distribution
            probs   = F.softmax(logits, dim=-1)    # [B, vocab_size]
            idx_next = torch.multinomial(probs, num_samples=1)  # [B, 1]

            # Append to sequence
            idx = torch.cat([idx, idx_next], dim=1)   # [B, T+1]

        return idx


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check
    model = GPTLanguageModel(vocab_size=65, n_embd=64, block_size=64, n_layer=4, n_head=4)
    total = count_parameters(model)
    print(f"GPT model created — {total:,} parameters")

    # Forward pass
    x = torch.randint(0, 65, (2, 64))
    logits, loss = model(x, x)
    print(f"Input:   {tuple(x.shape)}")
    print(f"Logits:  {tuple(logits.shape)}")
    print(f"Loss:    {loss.item():.4f}  (expect ~ln(65) ≈ {math.log(65):.2f} at init)")
