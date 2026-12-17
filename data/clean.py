
import json
import re
import unicodedata
from pathlib import Path

INPUT_PATH = Path("data/raw/dia2_diverse_sample.jsonl")
OUTPUT_PATH = Path("data/processed/dia2_clean_sample.jsonl")


def clean_text(text):
    if not isinstance(text, str):
        return ""

    # Normalize Unicode representation
    text = unicodedata.normalize("NFC", text)

    # Remove UTF-8 BOM
    text = text.replace("\ufeff", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove control characters except newline and tab
    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char) != "Cc"
    )

    # Replace tabs with spaces
    text = text.replace("\t", " ")

    # Remove repeated spaces
    text = re.sub(r" {2,}", " ", text)

    # Clean spaces around newlines
    text = re.sub(r" *\n *", "\n", text)

    # Limit excessive blank lines to two
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_dataset():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_records = 0
    empty_records = 0

    with INPUT_PATH.open("r", encoding="utf-8") as source:
        with OUTPUT_PATH.open("w", encoding="utf-8") as destination:

            for line in source:
                record = json.loads(line)

                original_text = record.get("text", "") or ""
                cleaned = clean_text(original_text)

                record["text"] = cleaned

                if not cleaned:
                    empty_records += 1

                destination.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

                total_records += 1

    print("\n========== CLEANING REPORT ==========")
    print(f"Total records: {total_records}")
    print(f"Empty records: {empty_records}")
    print(f"Output file: {OUTPUT_PATH}")
    print("Cleaning completed successfully!")


if __name__ == "__main__":
    clean_dataset()
