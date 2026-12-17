
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

INPUT_PATH = Path("data/raw/dia2_diverse_sample.jsonl")

groups = defaultdict(list)

with INPUT_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        groups[record.get("source", "UNKNOWN")].append(record)

print("\n========== SOURCE QUALITY AUDIT ==========")

for source, records in sorted(groups.items()):

    lengths = []
    arabic_ratios = []
    whitespace_ratios = []

    for record in records:
        text = record.get("text", "") or ""

        lengths.append(len(text))

        if text:
            arabic_count = len(
                re.findall(r"[\u0600-\u06FF]", text)
            )
            arabic_ratios.append(arabic_count / len(text))

            whitespace_count = len(
                re.findall(r"\s", text)
            )
            whitespace_ratios.append(
                whitespace_count / len(text)
            )

    print(f"\n{'=' * 45}")
    print(f"SOURCE: {source}")
    print(f"Documents: {len(records)}")
    print(f"Average length: {mean(lengths):,.1f}")
    print(f"Median length: {median(lengths):,.1f}")
    print(
        f"Average Arabic ratio: "
        f"{mean(arabic_ratios) * 100:.2f}%"
    )
    print(
        f"Average whitespace ratio: "
        f"{mean(whitespace_ratios) * 100:.2f}%"
    )

    print("\nExamples:")

    for index, record in enumerate(records[:2], start=1):
        text = record.get("text", "")

        print(f"\nExample {index}:")
        print(text[:700])

print("\n========== AUDIT COMPLETED ==========")
