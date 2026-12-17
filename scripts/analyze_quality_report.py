
import json
from collections import Counter, defaultdict
from pathlib import Path


INPUT_PATH = Path("data/processed/dia2_500_quality_report.jsonl")


def analyze_quality_report():
    reason_counts = Counter()
    status_counts = Counter()
    source_stats = defaultdict(Counter)

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            classification = record["classification"]
            status = classification["status"]
            source = record.get("source") or "Unknown"

            status_counts[status] += 1
            source_stats[source][status] += 1

            for reason in classification["reasons"]:
                reason_counts[reason] += 1

    print("\n========== CLASSIFICATION REASONS ==========")

    if reason_counts:
        for reason, count in reason_counts.most_common():
            print(f"{reason}: {count}")
    else:
        print("No classification reasons found.")

    print("\n========== RESULTS BY SOURCE ==========")

    for source, counts in sorted(source_stats.items()):
        total = sum(counts.values())

        print(f"\nSource: {source}")
        print(f"Total: {total}")

        for status in ["ACCEPTED", "REVIEW", "REJECTED"]:
            count = counts[status]
            percentage = count / total * 100 if total else 0

            print(
                f"{status}: {count} ({percentage:.2f}%)"
            )

    print("\n========== STATUS TOTALS ==========")

    for status in ["ACCEPTED", "REVIEW", "REJECTED"]:
        print(f"{status}: {status_counts[status]}")


if __name__ == "__main__":
    analyze_quality_report()
