
from huggingface_hub import HfApi

REPO_ID = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"

api = HfApi()

print("Listing DIA2 Parquet files...")

files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset"
)

parquet_files = sorted(
    name for name in files
    if name.endswith(".parquet")
)

print(f"\nTotal Parquet files: {len(parquet_files)}")

print("\nFirst 20 files:")
for name in parquet_files[:20]:
    print(name)

print("\nLast 20 files:")
for name in parquet_files[-20:]:
    print(name)
