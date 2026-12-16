
from pathlib import Path
import sys

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Tokenizer imports
from tokenizer.bpe import (
    train_tokenizer_from_corpus,
    save_tokenizer,
)


# Corpus path
corpus_path = (
    PROJECT_ROOT / "data" / "raw" / "tokenizer_corpus.txt"
)


# Train tokenizer
vocab, merges = train_tokenizer_from_corpus(
    corpus_path=str(corpus_path),
    target_vocab_size=8192,
    min_frequency=2,
    show_progress=True,
)


# Display results
print("\nTokenizer training completed!")
print("Final vocabulary size:", len(vocab))
print("Number of merges:", len(merges))

print("\nFirst 10 merges:")
for index, pair in enumerate(merges[:10]):
    print(f"{index}: {pair}")


# Validate vocabulary
assert len(vocab) == 260 + len(merges)


# Save tokenizer artifacts
output_dir = PROJECT_ROOT / "tokenizer" / "artifacts"

save_tokenizer(
    vocab=vocab,
    merges=merges,
    output_dir=str(output_dir),
)

print("\nTokenizer artifacts saved to:", output_dir)
