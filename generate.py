"""
generate.py — Interactive Text Generation
==========================================
Run: python generate.py
     python generate.py --prompt "HAMLET:" --tokens 500 --temp 0.8

Loads the trained checkpoint and generates text from a prompt.
"""

import argparse
import torch
from model import GPTLanguageModel

# ──────────────────────────────────────────────────────────────────────────────
# Args
# ──────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Generate text with the Mini GPT")
parser.add_argument("--checkpoint", type=str, default="checkpoints/model.pt", help="Path to checkpoint")
parser.add_argument("--prompt",     type=str, default="",    help="Starting text (leave empty for blank)")
parser.add_argument("--tokens",     type=int, default=500,   help="Number of tokens to generate")
parser.add_argument("--temp",       type=float, default=0.8, help="Sampling temperature (0.5=focused, 1.5=creative)")
parser.add_argument("--top_k",      type=int, default=None,  help="Top-k sampling (optional)")
args = parser.parse_args()

# ──────────────────────────────────────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────────────────────────────────────
device = (
    "mps"   if torch.backends.mps.is_available() else
    "cuda"  if torch.cuda.is_available() else
    "cpu"
)

# ──────────────────────────────────────────────────────────────────────────────
# Load checkpoint
# ──────────────────────────────────────────────────────────────────────────────
print(f"\n📂 Loading checkpoint: {args.checkpoint}")
checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

vocab_size = checkpoint["vocab_size"]
stoi       = checkpoint["stoi"]
itos       = checkpoint["itos"]
config     = checkpoint["config"]

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join([itos[i] for i in l])

# Rebuild model with saved config
model = GPTLanguageModel(
    vocab_size = vocab_size,
    **config,
).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print(f"✅ Model loaded — {total_params:,} parameters")
print(f"   Config: {config}")

# ──────────────────────────────────────────────────────────────────────────────
# Encode prompt
# ──────────────────────────────────────────────────────────────────────────────
if args.prompt:
    encoded = encode(args.prompt)
    if len(encoded) < len(args.prompt):
        print(f"⚠️  Some characters in prompt not in vocabulary — they were skipped.")
    context = torch.tensor([encoded], dtype=torch.long, device=device)
    print(f"\n📝 Prompt ({len(encoded)} tokens): {repr(args.prompt)}")
else:
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(f"\n📝 No prompt — starting from scratch.")

# ──────────────────────────────────────────────────────────────────────────────
# Generate
# ──────────────────────────────────────────────────────────────────────────────
print(f"\n🎭 Generating {args.tokens} tokens  (temperature={args.temp})...")
print("=" * 60)

with torch.no_grad():
    generated = model.generate(
        context,
        max_new_tokens = args.tokens,
        temperature    = args.temp,
        top_k          = args.top_k,
    )

output = decode(generated[0].tolist())

# Show prompt in dim, generated text in normal
if args.prompt:
    print(args.prompt, end="")
    print(output[len(args.prompt):])
else:
    print(output)

print("=" * 60)
print(f"\n💡 Tips:")
print(f"   Lower temperature (--temp 0.5) = more focused, repetitive")
print(f"   Higher temperature (--temp 1.5) = more creative, chaotic")
print(f"   Try: python generate.py --prompt 'HAMLET:' --temp 0.6")
