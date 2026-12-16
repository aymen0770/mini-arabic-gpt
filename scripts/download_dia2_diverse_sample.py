
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_url

REPO_ID = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"

SHARD_IDS = [0, 42, 85, 128, 170]
RECORDS_PER_SHARD = 10

OUTPUT_PATH = Path("data/raw/dia2_diverse_sample.jsonl")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

total_records = 0

print("Creating a diverse DIA2 sample...")

with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:

    for shard_id in SHARD_IDS:
        filename = f"corpus_{shard_id:04d}.parquet"

        print(f"\nReading {filename}...")

        url = hf_hub_url(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="dataset"
        )

        dataset = load_dataset(
            "parquet",
            data_files={"train": url},
            split="train",
            streaming=True,
            token=True
        )

        shard_count = 0

        for record in dataset:
            record["shard"] = filename

            output_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            shard_count += 1
            total_records += 1

            if shard_count >= RECORDS_PER_SHARD:
                break

        print(f"Saved {shard_count} records from {filename}")

print("\nSample creation completed!")
print(f"Total records: {total_records}")
print(f"Output: {OUTPUT_PATH}")
print(f"Size: {OUTPUT_PATH.stat().st_size / (1024 ** 2):.2f} MB")
