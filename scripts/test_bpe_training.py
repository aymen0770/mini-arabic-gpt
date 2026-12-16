
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import (
    build_initial_vocab,
    train_bpe,
)


# Small synthetic corpus
sequences = [
    [10, 20, 10, 20],
    [10, 20, 10],
    [10, 20],
]

vocab = build_initial_vocab()

trained_vocab, merges = train_bpe(
    sequences=sequences,
    vocab=vocab,
    target_vocab_size=263,
    min_frequency=2,
)

print("Initial vocabulary size: 260")
print("Final vocabulary size:", len(trained_vocab))
print("Merges:", merges)

# First merge must be (10, 20)
assert merges[0] == (10, 20)

# At least one merge should have occurred.
assert len(merges) >= 1

# New token must have correct byte representation.
assert trained_vocab[260] == (
    trained_vocab[10] + trained_vocab[20]
)

print("\nBPE training test passed!")
