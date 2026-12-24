
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import (
    INITIAL_VOCAB_SIZE,
    load_tokenizer,
)


def main():
    artifacts_dir = PROJECT_ROOT / "tokenizer" / "artifacts"

    # Load saved tokenizer.
    loaded_vocab, loaded_merges, config = load_tokenizer(
        str(artifacts_dir)
    )

    print("Loaded vocabulary size:", len(loaded_vocab))
    print("Loaded merges:", len(loaded_merges))
    print("Config vocabulary size:", config["vocab_size"])

    # Validate basic properties.
    assert len(loaded_vocab) == INITIAL_VOCAB_SIZE + len(loaded_merges)
    assert config["vocab_size"] == len(loaded_vocab)
    assert config["num_merges"] == len(loaded_merges)

    # Verify vocabulary consistency.
    for token_id, token_bytes in loaded_vocab.items():
        assert isinstance(token_id, int)
        assert isinstance(token_bytes, bytes)

    # Verify merge consistency.
    for left_id, right_id in loaded_merges:
        assert left_id in loaded_vocab
        assert right_id in loaded_vocab

    # Verify that every merge creates the expected token.
    for index, (left_id, right_id) in enumerate(loaded_merges):
        new_token_id = INITIAL_VOCAB_SIZE + index

        assert loaded_vocab[new_token_id] == (
            loaded_vocab[left_id] + loaded_vocab[right_id]
        )

    print("\nTokenizer loading test passed!")


if __name__ == "__main__":
    main()
