"""
╔══════════════════════════════════════════════════════════════════╗
║  STAGE 5: BPE TOKENIZATION — How GPT-4 & Claude tokenize text    ║
║  Run: python stages/05_bpe_tokenizer.py                          ║
╚══════════════════════════════════════════════════════════════════╝

In Stage 1, we used CHARACTER-LEVEL tokenization (65 tokens).
Problem: A 64-token context window only fits ~10 words!

Real LLMs (GPT-4, Claude, Llama) use BPE (Byte Pair Encoding):
  1. Start with individual characters (or UTF-8 bytes)
  2. Count all adjacent pairs in the training corpus
  3. Merge the most frequent pair into a single new token
  4. Repeat until you reach your target vocabulary size!

Result: Common words ("the", "ing", "HAMLET") become 1 token,
compressing text by ~3–4× while still handling any unknown word.
"""

from collections import Counter


def get_pair_stats(ids: list[int]) -> Counter[tuple[int, int]]:
    """Count frequency of every adjacent pair of token IDs."""
    return Counter(zip(ids, ids[1:]))


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    merged = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class SimpleBPE:
    """Minimal Byte Pair Encoding tokenizer built from scratch."""

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, str] = {}

    def train(self, text: str, num_merges: int = 30, verbose: bool = True) -> None:
        """Learn `num_merges` subword merges from raw text."""
        chars = sorted(set(text))
        self.vocab = {i: ch for i, ch in enumerate(chars)}
        char_to_id = {ch: i for i, ch in enumerate(chars)}
        ids = [char_to_id[ch] for ch in text]

        if verbose:
            print(f"Initial vocab size: {len(self.vocab)} chars | Corpus length: {len(ids)} tokens")

        for step in range(num_merges):
            stats = get_pair_stats(ids)
            if not stats:
                break
            best_pair, count = stats.most_common(1)[0]
            if count < 2:
                break

            new_id = len(self.vocab)
            ids = merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            if verbose and (step < 10 or step == num_merges - 1):
                p0, p1 = repr(self.vocab[best_pair[0]]), repr(self.vocab[best_pair[1]])
                print(f"  Merge {step + 1:2d}: {p0} + {p1} → {repr(self.vocab[new_id])} (count={count}, new len={len(ids)})")

    def encode(self, text: str) -> list[int]:
        """Encode text using learned BPE merges (lowest merge-rank first)."""
        reverse_base = {v: k for k, v in self.vocab.items() if len(v) == 1}
        ids = [reverse_base[ch] for ch in text if ch in reverse_base]

        while len(ids) >= 2:
            stats = get_pair_stats(ids)
            # Pick the pair that was merged earliest during training
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge_pair(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a string."""
        return "".join(self.vocab[i] for i in ids)


if __name__ == "__main__":
    sample = """
    HAMLET: To be, or not to be, that is the question:
    Whether 'tis nobler in the mind to suffer
    The slings and arrows of outrageous fortune,
    Or to take arms against a sea of troubles,
    And by opposing end them. To die, to sleep,
    No more; and by a sleep to say we end
    The heart-ache and the thousand natural shocks
    That flesh is heir to.
    """

    print("=" * 60)
    print("STAGE 5: BPE SUBWORD TOKENIZATION")
    print("=" * 60)

    bpe = SimpleBPE()
    bpe.train(sample, num_merges=25, verbose=True)

    test_phrase = "To be, or not to be, to sleep"
    encoded = bpe.encode(test_phrase)
    decoded = bpe.decode(encoded)

    print(f"\n📝 Test phrase ({len(test_phrase)} chars): {repr(test_phrase)}")
    print(f"🔢 BPE tokens  ({len(encoded)} tokens): {encoded}")
    print(f"🧩 Pieces: {[bpe.vocab[i] for i in encoded]}")
    print(f"🔁 Decoded matches original: {decoded == test_phrase}")
    print(f"📉 Compression ratio: {len(test_phrase) / len(encoded):.2f}× fewer tokens than char-level!")
