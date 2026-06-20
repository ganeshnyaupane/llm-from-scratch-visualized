"""
╔══════════════════════════════════════════════════════════════════╗
║  STAGE 1: TOKENIZATION — How does text become numbers?           ║
║  Run: python stages/01_tokenizer.py                              ║
╚══════════════════════════════════════════════════════════════════╝

The very first step in any LLM pipeline:
  RAW TEXT → TOKENS (integers)

WHY? Neural networks operate on numbers, not strings.
Every character (or word-piece) must be mapped to an integer.

We'll use CHARACTER-LEVEL tokenization — simplest possible:
  'h' → 68,  'e' → 69,  'l' → 70 ... (or whatever mapping we choose)

Real LLMs (GPT-4) use BPE (Byte Pair Encoding) with 100k+ tokens.
Same idea, but compress common subwords into single tokens.
We keep it simple to understand the concept clearly.
"""

# ── Step 1: Get some text ─────────────────────────────────────────────────────

text = """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles."""

print("=" * 60)
print("STAGE 1: TOKENIZATION")
print("=" * 60)
print(f"\n📖 Sample text ({len(text)} characters):")
print(text[:100], "...")

# ── Step 2: Build vocabulary ──────────────────────────────────────────────────
# A "vocabulary" is the set of all unique characters our model knows about.

chars = sorted(set(text))  # Every unique character, sorted
vocab_size = len(chars)

print(f"\n📚 Vocabulary ({vocab_size} unique characters):")
print(repr("".join(chars)))

# ── Step 3: Create encoder & decoder ─────────────────────────────────────────
# We need two mappings:
#   stoi: string → integer  (for encoding text → numbers)
#   itos: integer → string  (for decoding numbers → text)

stoi = {ch: i for i, ch in enumerate(chars)}   # e.g. {'a': 3, 'b': 4, ...}
itos = {i: ch for i, ch in enumerate(chars)}   # e.g. {3: 'a', 4: 'b', ...}

def encode(text: str) -> list[int]:
    """Convert a string into a list of integers."""
    return [stoi[ch] for ch in text]

def decode(tokens: list[int]) -> str:
    """Convert a list of integers back into a string."""
    return "".join([itos[i] for i in tokens])

# ── Step 4: See it in action ──────────────────────────────────────────────────

sample = "To be"
encoded = encode(sample)
decoded = decode(encoded)

print(f"\n🔢 Encoding:  '{sample}'  →  {encoded}")
print(f"🔤 Decoding:  {encoded}  →  '{decoded}'")
print(f"\n✅ Round-trip successful: '{sample}' == '{decoded}'  →  {sample == decoded}")

# ── Step 5: Encode the full text ──────────────────────────────────────────────
# In real training, we encode the ENTIRE dataset into a long list of integers.

full_tokens = encode(text)
print(f"\n📊 Full text encoded: {len(text)} chars → {len(full_tokens)} tokens")
print(f"   First 30 tokens: {full_tokens[:30]}")
print(f"   (These are the integers the model actually sees during training!)")

# ── Step 6: What about subword tokenizers? ────────────────────────────────────
# GPT-4 uses tiktoken (BPE). The word "tokenization" might become:
#   "token" + "ization"  →  [3642, 1634]
# This allows a much smaller vocabulary to cover all possible text.

print("\n" + "─" * 60)
print("💡 KEY CONCEPTS:")
print("─" * 60)
print(f"  Vocabulary size:  {vocab_size} (chars we can encode)")
print(f"  Encode = text → list of ints  (input to the model)")
print(f"  Decode = list of ints → text  (output from the model)")
print(f"\n  Real LLMs use BPE tokenizers with ~50,000-100,000 tokens.")
print(f"  Same idea, just bigger vocabulary = more efficient encoding.")
print("\n✅ Stage 1 complete! Next: python stages/02_embeddings.py")
