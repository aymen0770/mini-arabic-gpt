
import json
from collections import Counter
from pathlib import Path

from data.quality import analyze_text_quality
from data.filtering import classify_document


INPUT_PATH = Path("data/processed/dia2_500_clean.jsonl")
OUTPUT_PATH = Path("data/processed/dia2_500_quality_report.jsonl")


def run_quality_pipeline():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    status_counts = Counter()
    total_records = 0

    with INPUT_PATH.open("r", encoding="utf-8") as source:
        with OUTPUT_PATH.open("w", encoding="utf-8") as destination:

            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)

                text = record.get("text", "")

                metrics = analyze_text_quality(text)
                classification = classify_document(metrics)

                result = {
                    "unique_id": record.get("unique_id"),
                    "source": record.get("source"),
                    "text_type": record.get("text_type"),
                    "quality_metrics": metrics,
                    "classification": classification,
                    "text": text,
                }

                destination.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )

                status = classification["status"]
                status_counts[status] += 1
                total_records += 1

    print("\n========== QUALITY PIPELINE REPORT ==========")
    print(f"Total documents: {total_records}")

    for status in ["ACCEPTED", "REVIEW", "REJECTED"]:
        count = status_counts[status]
        percentage = (
            count / total_records * 100
            if total_records > 0
            else 0
        )

        print(f"{status}: {count} ({percentage:.2f}%)")

    print(f"\nOutput file: {OUTPUT_PATH}")
    print("Quality pipeline completed successfully!")


if __name__ == "__main__":
    run_quality_pipeline()
