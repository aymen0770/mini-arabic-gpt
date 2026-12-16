
import json
from itertools import islice
from pathlib import Path

from datasets import load_dataset

DATASET_NAME = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"
SAMPLE_SIZE = 1000

OUTPUT_PATH = Path("data/raw/dia2_sample.jsonl")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

print("Connecting to DIA2...")

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

count = 0

print(f"Collecting up to {SAMPLE_SIZE} records...")

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    for record in islice(dataset, SAMPLE_SIZE):
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )
        count += 1

        if count % 100 == 0:
            print(f"Collected: {count}")

print("\nDownload completed!")
print(f"Records saved: {count}")
print(f"Output file: {OUTPUT_PATH}")
print(f"File size: {OUTPUT_PATH.stat().st_size / 1024:.2f} KB")
