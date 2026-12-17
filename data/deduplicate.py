
import json
from pathlib import Path

INPUT_PATH = Path("data/processed/dia2_500_clean.jsonl")
TARGET_ID = "3628"


def deduplicate_lines(text):
    """Remove exact duplicate non-empty lines while preserving order."""
    seen = set()
    result = []
    removed_count = 0

    for line in text.splitlines():
        if not line.strip():
            result.append(line)
            continue

        if line in seen:
            removed_count += 1
            continue

        seen.add(line)
        result.append(line)

    return "\n".join(result), removed_count


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if str(record.get("unique_id")) == TARGET_ID:
                original_text = record.get("text", "")
                cleaned_text, removed_count = deduplicate_lines(
                    original_text
                )

                print(f"Document ID: {TARGET_ID}")
                print(f"Original lines: {len(original_text.splitlines())}")
                print(f"Cleaned lines: {len(cleaned_text.splitlines())}")
                print(f"Removed duplicate lines: {removed_count}")

                print("\nFirst 1500 characters after cleaning:\n")
                print(cleaned_text[:1500])
                return

    print(f"Document {TARGET_ID} was not found.")


def process_dataset():
    output_path = Path("data/processed/dia2_500_deduplicated.jsonl")

    total_documents = 0
    total_removed_lines = 0

    with INPUT_PATH.open("r", encoding="utf-8") as source, \
         output_path.open("w", encoding="utf-8") as destination:

        for line in source:
            if not line.strip():
                continue

            record = json.loads(line)
            original_text = record.get("text", "")

            cleaned_text, removed = deduplicate_lines(original_text)

            record["text"] = cleaned_text
            record["dedup_removed_lines"] = removed

            destination.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            total_documents += 1
            total_removed_lines += removed

    print(f"Documents processed: {total_documents}")
    print(f"Duplicate lines removed: {total_removed_lines}")
    print(f"Output: {output_path}")



if __name__ == "__main__":
    process_dataset()

