
import json
from pathlib import Path

INPUT_PATH = Path("data/processed/dia2_500_quality_report.jsonl")

def main():
    count = 0

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if record["classification"]["status"] != "REVIEW":
                continue

            metrics = record["quality_metrics"]

            print("\n" + "=" * 60)
            print("ID:", record["unique_id"])
            print("Source:", record["source"])
            print("Words:", metrics["word_count"])
            print("Arabic ratio:", round(metrics["arabic_ratio"], 2))
            print("Reason:", record["classification"]["reasons"])
            print("Text:")
            print(record["text"])

            count += 1

    print(f"\nTotal review documents: {count}")


if __name__ == "__main__":
    main()
