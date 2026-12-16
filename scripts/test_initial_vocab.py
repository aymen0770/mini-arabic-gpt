
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import (
    build_initial_vocab,
    INITIAL_VOCAB_SIZE,
    BYTE_TOKEN_START,
)

vocab = build_initial_vocab()

print("Vocabulary size:", len(vocab))
print("PAD:", vocab[0])
print("UNK:", vocab[1])
print("BOS:", vocab[2])
print("EOS:", vocab[3])

assert len(vocab) == INITIAL_VOCAB_SIZE
assert vocab[BYTE_TOKEN_START] == b"\x00"
assert vocab[BYTE_TOKEN_START + 65] == b"A"
assert vocab[BYTE_TOKEN_START + 255] == b"\xff"

print("\nInitial vocabulary test passed!")
