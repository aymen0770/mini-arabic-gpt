
import json
from pathlib import Path


INPUT_PATH = Path("data/processed/dia2_quality_report.jsonl")


def inspect_rejected_documents():
    rejected_count = 0

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            classification = record["classification"]

            if classification["status"] != "REVIEW":
                continue

            rejected_count += 1

            metrics = record["quality_metrics"]
            text = record.get("text", "")

            print("\n" + "=" * 65)
            print(f"Document ID: {record.get('unique_id')}")
            print(f"Source: {record.get('source')}")
            print(f"Word count: {metrics['word_count']}")
            print(
                f"Arabic ratio: "
                f"{metrics['arabic_ratio']:.2%}"
            )
            print(f"Character count: {metrics['character_count']}")
            print(f"Reasons: {classification['reasons']}")

            print("\nText preview:")
            print(text)
            print("..." if len(text) > 300 else "")

    print("\n" + "=" * 65)
    print(f"Total rejected documents: {rejected_count}")


if __name__ == "__main__":
    inspect_rejected_documents()
