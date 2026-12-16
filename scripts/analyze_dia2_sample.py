
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

INPUT_PATH = Path("data/raw/dia2_sample.jsonl")

source_counts = Counter()
type_counts = Counter()
text_lengths = []
unique_ids = set()
duplicate_ids = 0
empty_texts = 0
total_records = 0
arabic_chars = 0
all_chars = 0
large_documents = 0

first_text = ""

with INPUT_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        total_records += 1

        text = record.get("text", "") or ""
        source = record.get("source", "UNKNOWN")
        text_type = record.get("text_type", "UNKNOWN")
        unique_id = record.get("unique_id")

        source_counts[source] += 1
        type_counts[text_type] += 1

        length = len(text)
        text_lengths.append(length)

        if not text.strip():
            empty_texts += 1

        if unique_id in unique_ids:
            duplicate_ids += 1
        unique_ids.add(unique_id)

        if length > 1_000_000:
            large_documents += 1

        arabic_chars += len(
            re.findall(r"[\u0600-\u06FF]", text)
        )
        all_chars += len(text)

        if not first_text and text.strip():
            first_text = text

file_size_mb = INPUT_PATH.stat().st_size / (1024 ** 2)

print("\n========== DIA2 SAMPLE REPORT ==========")
print(f"Total records: {total_records}")
print(f"File size: {file_size_mb:.2f} MB")
print(f"Empty texts: {empty_texts}")
print(f"Duplicate IDs: {duplicate_ids}")
print(f"Documents over 1 million characters: {large_documents}")

if text_lengths:
    print("\nText length statistics (characters):")
    print(f"Minimum: {min(text_lengths):,}")
    print(f"Maximum: {max(text_lengths):,}")
    print(f"Average: {mean(text_lengths):,.1f}")
    print(f"Median: {median(text_lengths):,.1f}")

if all_chars:
    print(
        f"\nArabic character ratio: "
        f"{arabic_chars / all_chars * 100:.2f}%"
    )

print("\nTop 15 sources:")
for source, count in source_counts.most_common(15):
    print(f"{source}: {count}")

print("\nText types:")
for text_type, count in type_counts.most_common():
    print(f"{text_type}: {count}")

print("\nFirst document preview:")
print(first_text[:500])

print("\n========================================")
