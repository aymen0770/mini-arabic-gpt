
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

INPUT_PATH = Path("data/raw/dia2_diverse_sample.jsonl")

sources = Counter()
shards = Counter()
types = Counter()

lengths = []
arabic_ratios = []
empty_count = 0
duplicate_ids = 0
seen_ids = set()

with INPUT_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        text = record.get("text", "") or ""
        source = record.get("source", "UNKNOWN")
        shard = record.get("shard", "UNKNOWN")
        text_type = record.get("text_type", "UNKNOWN")
        unique_id = record.get("unique_id")

        sources[source] += 1
        shards[shard] += 1
        types[text_type] += 1

        lengths.append(len(text))

        if not text.strip():
            empty_count += 1

        if unique_id in seen_ids:
            duplicate_ids += 1
        seen_ids.add(unique_id)

        if text:
            arabic_count = len(
                re.findall(r"[\u0600-\u06FF]", text)
            )
            arabic_ratios.append(arabic_count / len(text))

print("\n========== DIVERSE DIA2 REPORT ==========")

print(f"Total documents: {len(lengths)}")
print(f"Empty documents: {empty_count}")
print(f"Duplicate IDs: {duplicate_ids}")

if lengths:
    print("\nDocument lengths (characters):")
    print(f"Minimum: {min(lengths):,}")
    print(f"Maximum: {max(lengths):,}")
    print(f"Average: {mean(lengths):,.1f}")
    print(f"Median: {median(lengths):,.1f}")

if arabic_ratios:
    print(
        "\nAverage Arabic character ratio: "
        f"{mean(arabic_ratios) * 100:.2f}%"
    )

print("\nSources:")
for source, count in sources.most_common():
    print(f"{source}: {count}")

print("\nShards:")
for shard, count in shards.items():
    print(f"{shard}: {count}")

print("\nText types:")
for text_type, count in types.most_common():
    print(f"{text_type}: {count}")

print("\nFirst 3 document previews:")
with INPUT_PATH.open("r", encoding="utf-8") as file:
    for index, line in enumerate(file):
        if index == 3:
            break

        record = json.loads(line)
        print(f"\n--- Document {index + 1} ---")
        print(f"Source: {record.get('source')}")
        print(f"Text: {record.get('text', '')[:400]}")

print("\n========================================")
