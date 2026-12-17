
import json
from collections import Counter, defaultdict
from pathlib import Path

INPUT_PATH = Path("data/processed/dia2_500_clean.jsonl")

line_documents = defaultdict(list)

with INPUT_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        record = json.loads(line)
        text = record.get("text", "")
        unique_id = record.get("unique_id", "UNKNOWN")

        lines = [
            item.strip()
            for item in text.splitlines()
            if len(item.strip()) >= 15
        ]

        counts = Counter(lines)

        for content, count in counts.items():
            if count > 1:
                print(
                    f"ID: {unique_id} | "
                    f"Occurrences: {count} | "
                    f"Line: {content[:150]}"
                )

        for content in set(lines):
            line_documents[content].append(unique_id)

print("\n========== CROSS-DOCUMENT REPETITION ==========")

for content, ids in line_documents.items():
    if len(ids) >= 3:
        print(f"\nDocuments: {len(ids)}")
        print(f"IDs: {ids}")
        print(f"Text: {content[:150]}")
