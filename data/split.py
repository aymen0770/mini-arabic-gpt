
from pathlib import Path
import random


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "corpus_clean.txt"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

RANDOM_SEED = 42

TRAIN_RATIO = 0.90
VALIDATION_RATIO = 0.05
TEST_RATIO = 0.05


def load_documents(path: Path):
    content = path.read_text(encoding="utf-8")
    return [
        doc.strip()
        for doc in content.split("\n\n")
        if doc.strip()
    ]



def split_documents(documents):
    random.seed(RANDOM_SEED)

    documents = documents.copy()
    random.shuffle(documents)

    total = len(documents)

    if total < 3:
        raise ValueError(
            "At least 3 documents are required for train, "
            "validation, and test splits."
        )

    if total < 20:
        # Small dataset: guarantee at least one document per split
        train_count = total - 2
        validation_count = 1
        test_count = 1
    else:
        train_count = int(total * TRAIN_RATIO)
        validation_count = int(total * VALIDATION_RATIO)
        test_count = total - train_count - validation_count

        # Guarantee non-empty validation and test sets
        if validation_count == 0:
            validation_count = 1
            train_count -= 1

        if test_count == 0:
            test_count = 1
            train_count -= 1

    train_docs = documents[:train_count]
    validation_docs = documents[
        train_count:train_count + validation_count
    ]
    test_docs = documents[train_count + validation_count:]

    return train_docs, validation_docs, test_docs



def save_split(documents, filename):
    output_path = SPLITS_DIR / filename

    output_path.write_text(
        "\n\n".join(documents),
        encoding="utf-8"
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    documents = load_documents(INPUT_FILE)

    train_docs, validation_docs, test_docs = split_documents(
        documents
    )

    save_split(train_docs, "train.txt")
    save_split(validation_docs, "validation.txt")
    save_split(test_docs, "test.txt")

    print("Dataset splitting completed!")
    print("Train documents:", len(train_docs))
    print("Validation documents:", len(validation_docs))
    print("Test documents:", len(test_docs))


if __name__ == "__main__":
    main()
