
from collections import Counter
from datasets import load_dataset

DATASET_NAME = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"
SAMPLE_SIZE = 2000


def main():
    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True,
    )

    source_counts = Counter()

    for index, record in enumerate(dataset):
        source = record.get("source", "UNKNOWN")
        source_counts[source] += 1

        if index + 1 >= SAMPLE_SIZE:
            break

    print(f"\nScanned documents: {sum(source_counts.values())}")
    print("\nSource distribution:")

    for source, count in source_counts.most_common():
        percentage = count / SAMPLE_SIZE * 100
        print(f"{source}: {count} ({percentage:.2f}%)")


if __name__ == "__main__":
    main()
