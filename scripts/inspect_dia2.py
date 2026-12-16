
from datasets import load_dataset

DATASET_NAME = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"

print("Connecting to DIA2...")

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

print("\nReading the first record...")
first_record = next(iter(dataset))

print("\nAvailable columns:")
for column in first_record.keys():
    print(f"- {column}")

print("\nFirst record preview:")
for column, value in first_record.items():
    preview = repr(value)
    if len(preview) > 500:
        preview = preview[:500] + "..."
    print(f"\n{column}: {preview}")

print("\nDIA2 inspection completed successfully!")
