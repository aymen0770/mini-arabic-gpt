
from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import ByteLevelBPETokenizer


ARTIFACTS_DIR = PROJECT_ROOT / "tokenizer" / "artifacts"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SPLIT_FILES = [
    "train.txt",
    "validation.txt",
    "test.txt",
]


def main():
    tokenizer = ByteLevelBPETokenizer.load(
        str(ARTIFACTS_DIR)
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for filename in SPLIT_FILES:
        input_path = SPLITS_DIR / filename

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        text = input_path.read_text(encoding="utf-8")

        token_ids = tokenizer.encode(text)

        output_name = filename.replace(".txt", ".json")
        output_path = PROCESSED_DIR / output_name

        output_path.write_text(
            json.dumps(token_ids, ensure_ascii=False),
            encoding="utf-8"
        )

        print(f"{filename}:")
        print("  Characters:", len(text))
        print("  Tokens:", len(token_ids))
        print("  Saved to:", output_path)


if __name__ == "__main__":
    main()
