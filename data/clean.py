
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.encoding import detect_mojibake, repair_encoding

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "dia2_500_sample.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "dia2_500_clean.jsonl"


def clean_text(text, repair: bool = False):
    if not isinstance(text, str):
        return ""

    if repair:
        text, _, _ = repair_encoding(text)

    # Remove UTF-8 BOM
    text = text.replace("\ufeff", "")

    # Normalize Unicode representation
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null bytes and control characters except newline and tab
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


def clean_jsonl_file(input_path=INPUT_PATH, output_path=OUTPUT_PATH, text_field="text"):
    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()

    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    if src == dst:
        raise ValueError("Output path must not overwrite the input file.")

    dst.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "total_records": 0,
        "empty_records": 0,
        "repaired_records": 0,
        "already_valid_records": 0,
        "suspicious_unrepaired_records": 0,
    }

    with src.open("r", encoding="utf-8") as source:
        with dst.open("w", encoding="utf-8") as destination:
            for line in source:
                if not line.strip():
                    continue

                record = json.loads(line)
                original_text = record.get(text_field, "") or ""

                repaired_text, was_repaired, _ = repair_encoding(original_text)
                cleaned = clean_text(repaired_text, repair=False)

                record[text_field] = cleaned

                if was_repaired:
                    stats["repaired_records"] += 1
                else:
                    if detect_mojibake(cleaned)["is_suspicious"]:
                        stats["suspicious_unrepaired_records"] += 1
                    else:
                        stats["already_valid_records"] += 1

                if not cleaned:
                    stats["empty_records"] += 1

                destination.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

                stats["total_records"] += 1

    return stats


def clean_dataset():
    stats = clean_jsonl_file(INPUT_PATH, OUTPUT_PATH)
    print("\n========== CLEANING REPORT ==========")
    print(f"Total records: {stats['total_records']}")
    print(f"Empty records: {stats['empty_records']}")
    print(f"Encoding repaired: {stats['repaired_records']}")
    print(f"Already valid: {stats['already_valid_records']}")
    print(f"Suspicious unrepaired: {stats['suspicious_unrepaired_records']}")
    print(f"Output file: {OUTPUT_PATH}")
    print("Cleaning completed successfully!")


def main():
    parser = argparse.ArgumentParser(description="Clean and safely repair a JSONL corpus.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    stats = clean_jsonl_file(args.input, args.output)
    print("\n========== CLEANING REPORT ==========")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Output file: {args.output}")


if __name__ == "__main__":
    main()
