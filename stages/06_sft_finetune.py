"""
╔══════════════════════════════════════════════════════════════════╗
║  STAGE 6: SUPERVISED FINE-TUNING (SFT) — From autocomplete       ║
║           to instruction following                               ║
║  Run: python stages/06_sft_finetune.py                           ║
╚══════════════════════════════════════════════════════════════════╝

Pre-training teaches a model to predict the next token on raw text.
If you ask a pre-trained model "Who wrote Hamlet?", it might just
continue with another question: "Who wrote Macbeth?"

SFT (Supervised Fine-Tuning) turns a base model into an assistant:
  1. Format examples as conversations:
       User: <prompt>\nAssistant: <response>\n
  2. Compute cross-entropy loss ONLY on the <response> tokens!
     (We mask out User tokens with ignore_index = -100)
  3. Train for a few steps with a smaller learning rate.

This script loads checkpoints/model.pt (if available) and demonstrates
SFT loss masking + fine-tuning on tiny Shakespeare Q&A pairs.
"""

import os
import sys
import torch
import torch.nn.functional as F

# Allow importing model.py from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPTLanguageModel


# Tiny instruction-following dataset in Shakespearean style
SFT_EXAMPLES = [
    ("Who art thou?", "I am a tiny language model trained on Shakespeare."),
    ("What is love?", "Love is a smoke raised with the fume of sighs."),
    ("To be or not?", "That is the question we must answer with care."),
    ("Greet the king.", "All hail, great king, may wisdom guide thy crown."),
    ("Speak of hope.", "Hope is a waking dream that lights the darkest night."),
]


def format_sft_pair(prompt: str, response: str) -> tuple[str, int]:
    """Return formatted dialogue and the character index where the answer begins."""
    prefix = f"User: {prompt}\nAssistant: "
    full = prefix + response + "\n"
    return full, len(prefix)


def prepare_sft_batch(
    examples: list[tuple[str, str]],
    stoi: dict[str, int],
    block_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build (x, y) tensors where prompt tokens in `y` are masked with -100.
    PyTorch's F.cross_entropy(..., ignore_index=-100) skips masked positions!
    """
    xs, ys = [], []
    for prompt, response in examples:
        full_text, answer_start = format_sft_pair(prompt, response)
        ids = [stoi[c] for c in full_text if c in stoi]
        # Truncate to block_size + 1
        ids = ids[: block_size + 1]
        if len(ids) < 2:
            continue

        x = ids[:-1]
        y = ids[1:]

        # Mask out the prompt tokens (anything before answer_start - 1 in shifted targets)
        masked_y = [
            -100 if i < (answer_start - 1) else tok
            for i, tok in enumerate(y)
        ]

        # Pad to block_size
        pad_len = block_size - len(x)
        x = x + [0] * pad_len
        masked_y = masked_y + [-100] * pad_len

        xs.append(x)
        ys.append(masked_y)

    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


if __name__ == "__main__":
    device = (
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else
        "cpu"
    )
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints", "model.pt")

    print("=" * 60)
    print("STAGE 6: SUPERVISED FINE-TUNING (SFT)")
    print("=" * 60)

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        stoi, itos = ckpt["stoi"], ckpt["itos"]
        model = GPTLanguageModel(vocab_size=ckpt["vocab_size"], **ckpt["config"]).to(device)
        model.load_state_dict(ckpt["model_state"])
        block_size = ckpt["config"]["block_size"]
        print(f"📂 Loaded pre-trained checkpoint: {ckpt_path}")
    else:
        chars = sorted(set("".join(p + r for p, r in SFT_EXAMPLES) + "User: \nAssistant:"))
        stoi = {c: i for i, c in enumerate(chars)}
        itos = {i: c for i, c in enumerate(chars)}
        block_size = 64
        model = GPTLanguageModel(vocab_size=len(chars), n_embd=64, block_size=block_size, n_layer=4, n_head=4).to(device)
        print("⚠️  No checkpoint found — using a fresh demo model.")

    x, y = prepare_sft_batch(SFT_EXAMPLES, stoi, block_size, device)
    print(f"\n🎭 Prepared {x.shape[0]} SFT examples | Masked prompt tokens (-100): {(y == -100).sum().item()}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    for step in range(1, 101):
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1, 25, 50, 100):
            print(f"  SFT Step {step:3d}/100 | Assistant-only Loss: {loss.item():.4f}")

    # Test generation after SFT
    model.eval()
    test_prompt = "User: Who art thou?\nAssistant: "
    ctx = torch.tensor([[stoi[c] for c in test_prompt if c in stoi]], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(ctx, max_new_tokens=50, temperature=0.7, top_k=20)
    print(f"\n💬 Sample SFT output:\n{''.join(itos[i] for i in out[0].tolist())}")
