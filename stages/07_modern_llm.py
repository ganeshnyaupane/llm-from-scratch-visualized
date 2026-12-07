"""
╔══════════════════════════════════════════════════════════════════╗
║  STAGE 7: MODERN LLM UPGRADES — RMSNorm, SwiGLU & RoPE           ║
║  Run: python stages/07_modern_llm.py                             ║
╚══════════════════════════════════════════════════════════════════╝

Our mini GPT in model.py follows the classic GPT-2 design:
  • Learned Positional Embeddings
  • LayerNorm
  • ReLU Feed-Forward Network

Modern open-weights LLMs (Llama 3, Gemma 2, Qwen 2.5, Mistral)
keep the exact same Transformer skeleton, but upgrade 3 components:
  1. RMSNorm   — simpler & faster than LayerNorm (no mean subtraction)
  2. SwiGLU    — gated FFN (SiLU(xW₁) ⊙ xW₃) W₂ for better capacity
  3. RoPE      — Rotary Position Embeddings: rotates Q and K vectors
                 by angle θ·pos so attention naturally sees relative
                 distances and generalizes to longer contexts!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama / Gemma / Qwen)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """Gated Linear Unit with SiLU/Swish activation (replaces ReLU MLP)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up   = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """
    Apply Rotary Position Embeddings (RoPE) to Q or K of shape [B, T, head_dim].
    Rotates consecutive pairs (x_2i, x_2i+1) by position-dependent angles.
    """
    _, T, D = x.shape
    assert D % 2 == 0, "head_dim must be even for RoPE"
    half = D // 2

    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device).float() / half))
    pos = torch.arange(T, device=x.device).float()
    angles = torch.outer(pos, freqs)  # [T, half]
    cos = angles.cos().unsqueeze(0)   # [1, T, half]
    sin = angles.sin().unsqueeze(0)   # [1, T, half]

    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 7: MODERN LLM UPGRADES (RMSNorm + SwiGLU + RoPE)")
    print("=" * 60)

    B, T, C, head_dim = 2, 16, 64, 16
    x = torch.randn(B, T, C)

    norm = RMSNorm(C)
    ffn  = SwiGLU(C, hidden_dim=int(4 * C * 2 / 3))
    q    = torch.randn(B, T, head_dim)
    q_rot = apply_rope(q)

    print(f"RMSNorm output shape: {tuple(norm(x).shape)}  (unit RMS ≈ {norm(x).pow(2).mean(-1).sqrt().mean():.3f})")
    print(f"SwiGLU  output shape: {tuple(ffn(x).shape)}")
    print(f"RoPE    norm preserved: {torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)}")
    print("\n✅ All 3 modern building blocks verified!")
