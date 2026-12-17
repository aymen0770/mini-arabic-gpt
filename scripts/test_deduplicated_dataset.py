
import json
from pathlib import Path

ORIGINAL = Path("data/processed/dia2_500_clean.jsonl")
OUTPUT = Path("data/processed/dia2_500_deduplicated.jsonl")


def load_records(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    original = load_records(ORIGINAL)
    cleaned = load_records(OUTPUT)

    assert len(original) == len(cleaned), "Document count changed"

    for before, after in zip(original, cleaned):
        assert before["unique_id"] == after["unique_id"]
        assert after["dedup_removed_lines"] >= 0

    original_chars = sum(len(item["text"]) for item in original)
    cleaned_chars = sum(len(item["text"]) for item in cleaned)

    print(f"Original documents: {len(original)}")
    print(f"Cleaned documents: {len(cleaned)}")
    print(f"Original characters: {original_chars:,}")
    print(f"Cleaned characters: {cleaned_chars:,}")
    print(f"Characters removed: {original_chars - cleaned_chars:,}")
    print("All integrity checks passed.")


if __name__ == "__main__":
    main()
