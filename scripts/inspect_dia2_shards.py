
from collections import Counter
from itertools import islice

from datasets import load_dataset
from huggingface_hub import hf_hub_url

REPO_ID = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"

SHARD_IDS = [0, 42, 85, 128, 170]
ROWS_PER_SHARD = 100

for shard_id in SHARD_IDS:
    filename = f"corpus_{shard_id:04d}.parquet"

    print(f"\n{'=' * 50}")
    print(f"Inspecting: {filename}")
    print("=" * 50)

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

    sources = Counter()
    types = Counter()

    for record in islice(dataset, ROWS_PER_SHARD):
        sources[record.get("source", "UNKNOWN")] += 1
        types[record.get("text_type", "UNKNOWN")] += 1

    print("Sources:")
    for source, count in sources.items():
        print(f"  {source}: {count}")

    print("Text types:")
    for text_type, count in types.items():
        print(f"  {text_type}: {count}")
