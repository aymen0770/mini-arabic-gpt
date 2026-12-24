
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.encoding import repair_encoding
from data.quality import analyze_text_quality
from data.filtering import classify_document


INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "dia2_500_deduplicated.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "dia2_500_quality_report.jsonl"


def run_quality_pipeline(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    text_field: str = "text",
):
    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()

    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    if src == dst:
        raise ValueError("Output path must not overwrite the input file.")

    dst.parent.mkdir(parents=True, exist_ok=True)

    status_counts = Counter()
    total_records = 0
    encoding_repaired_count = 0
    already_valid_count = 0
    duplicate_count = 0
    total_words = 0
    total_chars = 0
    total_arabic_chars = 0
    seen_hashes = set()

    with src.open("r", encoding="utf-8") as source:
        with dst.open("w", encoding="utf-8") as destination:
            for line in source:
                if not line.strip():
                    continue

                record = json.loads(line)
                raw_text = record.get(text_field, "") or ""
                text, was_repaired, repair_method = repair_encoding(raw_text)

                if was_repaired:
                    encoding_repaired_count += 1
                else:
                    already_valid_count += 1

                doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                is_duplicate = doc_hash in seen_hashes
                if is_duplicate:
                    duplicate_count += 1
                else:
                    seen_hashes.add(doc_hash)

                metrics = analyze_text_quality(text)
                classification = classify_document(metrics)

                result = {
                    "unique_id": record.get("unique_id"),
                    "source": record.get("source"),
                    "text_type": record.get("text_type"),
                    "url": record.get("url") or record.get("URL"),
                    "shard": record.get("shard"),
                    "encoding_repaired": was_repaired,
                    "encoding_method": repair_method,
                    "is_duplicate": is_duplicate,
                    "quality_metrics": metrics,
                    "classification": classification,
                    "text": text,
                }

                destination.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )

                status_counts[classification["status"]] += 1
                total_records += 1
                total_words += metrics["word_count"]
                total_chars += metrics["character_count"]
                total_arabic_chars += metrics["arabic_char_count"]

    overall_arabic_ratio = (
        total_arabic_chars / total_chars if total_chars > 0 else 0.0
    )

    print("\n========== QUALITY PIPELINE REPORT ==========")
    print(f"Total documents: {total_records}")
    for status in ["ACCEPTED", "REVIEW", "REJECTED"]:
        count = status_counts[status]
        percentage = count / total_records * 100 if total_records > 0 else 0.0
        print(f"{status}: {count} ({percentage:.2f}%)")

    print(f"Duplicate documents: {duplicate_count}")
    print(f"Encoding repaired: {encoding_repaired_count}")
    print(f"Already valid encoding: {already_valid_count}")
    print(f"Total characters: {total_chars:,}")
    print(f"Total words: {total_words:,}")
    print(f"Overall Arabic character ratio: {overall_arabic_ratio:.2%}")
    print(f"\nOutput file: {dst}")
    print("Quality pipeline completed successfully!")

    return {
        "total_documents": total_records,
        "accepted": status_counts["ACCEPTED"],
        "review": status_counts["REVIEW"],
        "rejected": status_counts["REJECTED"],
        "duplicates": duplicate_count,
        "encoding_repaired": encoding_repaired_count,
        "already_valid": already_valid_count,
        "total_characters": total_chars,
        "total_words": total_words,
        "arabic_ratio": overall_arabic_ratio,
    }


def main():
    parser = argparse.ArgumentParser(description="Run quality report pipeline on a JSONL corpus.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    run_quality_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
