
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import ByteLevelBPETokenizer, INITIAL_VOCAB_SIZE


def main():
    artifacts_dir = PROJECT_ROOT / "tokenizer" / "artifacts"

    # Load the trained tokenizer
    tokenizer = ByteLevelBPETokenizer.load(str(artifacts_dir))

    print("Vocabulary size:", len(tokenizer.vocab))
    print("Number of merges:", len(tokenizer.merges))

    # Test encoding and decoding
    test_texts = [
        "مرحبا بالعالم",
        "الذكاء الاصطناعي",
        "Hello GPT!",
        "السَّلَامُ عَلَيْكُمْ",
        "😀 🚀",
        "Mini Arabic GPT 2026",
        "",
    ]

    for text in test_texts:
        token_ids = tokenizer.encode(text)
        decoded_text = tokenizer.decode(token_ids)

        print("\nOriginal:", repr(text))
        print("Token IDs:", token_ids)
        print("Decoded:", repr(decoded_text))

        assert decoded_text == text

    print("\nAll class tests passed!")

    # Verify tokenizer vocabulary structure
    assert len(tokenizer.vocab) == INITIAL_VOCAB_SIZE + len(tokenizer.merges)
    assert len(tokenizer.vocab) == tokenizer.config["vocab_size"]
    assert len(tokenizer.merges) == tokenizer.config["num_merges"]

    # Verify special token IDs
    assert tokenizer.vocab[0] == b"<PAD>"
    assert tokenizer.vocab[1] == b"<UNK>"
    assert tokenizer.vocab[2] == b"<BOS>"
    assert tokenizer.vocab[3] == b"<EOS>"

    # Verify all byte tokens exist
    for byte_value in range(256):
        token_id = 4 + byte_value
        assert token_id in tokenizer.vocab
        assert tokenizer.vocab[token_id] == bytes([byte_value])

    print("\nVocabulary integrity checks passed!")


if __name__ == "__main__":
    main()