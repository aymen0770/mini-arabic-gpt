
from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import ByteLevelBPETokenizer


tokenizer = ByteLevelBPETokenizer.load(
    str(PROJECT_ROOT / "tokenizer" / "artifacts")
)

processed_dir = PROJECT_ROOT / "data" / "processed"

split_names = ["train", "validation", "test"]

for split_name in split_names:
    file_path = processed_dir / f"{split_name}.json"

    token_ids = json.loads(
        file_path.read_text(encoding="utf-8")
    )

    # Check that the file contains a list
    assert isinstance(token_ids, list)

    # Check that every ID exists in the vocabulary
    for token_id in token_ids:
        assert token_id in tokenizer.vocab, (
            f"Unknown token ID {token_id} in {split_name}"
        )

    # Decode and verify that the IDs are valid
    decoded_text = tokenizer.decode(token_ids)
    assert isinstance(decoded_text, str)

    print(
        f"{split_name}: PASSED | "
        f"{len(token_ids)} tokens"
    )

print("\nAll encoded dataset tests passed!")
