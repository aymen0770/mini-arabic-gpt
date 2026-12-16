
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import (
    load_corpus,
    corpus_to_sequences,
)


corpus_path = (
    PROJECT_ROOT / "data" / "raw" / "tokenizer_corpus.txt"
)

samples = load_corpus(str(corpus_path))
sequences = corpus_to_sequences(samples)

print("Number of text samples:", len(samples))
print("Number of sequences:", len(sequences))

print("\nFirst sample:")
print(samples[0])

print("\nFirst sequence length:", len(sequences[0]))
print("First 15 token IDs:", sequences[0][:15])

assert len(samples) > 0
assert len(samples) == len(sequences)
assert all(len(sequence) > 0 for sequence in sequences)

assert all(
    4 <= token_id <= 259
    for sequence in sequences
    for token_id in sequence
)

print("\nCorpus loading test passed!")
