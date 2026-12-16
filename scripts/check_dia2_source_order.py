
from itertools import islice
from collections import Counter

from datasets import load_dataset

DATASET_NAME = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

# Skip the first 1000 records, then inspect the next 100.
records = islice(dataset, 1000, 1100)

sources = Counter()
types = Counter()

for record in records:
    sources[record.get("source", "UNKNOWN")] += 1
    types[record.get("text_type", "UNKNOWN")] += 1

print("\nSources in records 1001-1100:")
for source, count in sources.most_common():
    print(f"{source}: {count}")

print("\nText types:")
for text_type, count in types.most_common():
    print(f"{text_type}: {count}")
