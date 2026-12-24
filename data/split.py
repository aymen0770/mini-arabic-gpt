
import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "corpus_clean.txt"
DEFAULT_JSONL_INPUT = PROJECT_ROOT / "data" / "processed" / "dia2_500_quality_report.jsonl"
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


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                records.append(json.loads(line))
    return records


def _compute_split_counts(
    total: int,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Tuple[int, int, int]:
    if total < 3:
        raise ValueError(
            "At least 3 documents are required for train, "
            "validation, and test splits."
        )

    ratio_sum = train_ratio + validation_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {ratio_sum:.6f}."
        )
    if train_ratio <= 0 or validation_ratio <= 0 or test_ratio <= 0:
        raise ValueError("All split ratios must be positive.")

    if total < 20:
        # Small dataset: guarantee at least one document per split
        train_count = total - 2
        validation_count = 1
        test_count = 1
    else:
        train_count = int(total * train_ratio)
        validation_count = int(total * validation_ratio)
        test_count = total - train_count - validation_count

        # Guarantee non-empty validation and test sets
        if validation_count == 0:
            validation_count = 1
            train_count -= 1

        if test_count == 0:
            test_count = 1
            train_count -= 1

    return train_count, validation_count, test_count


def split_documents(
    documents,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
):
    """
    Split a list of documents reproducibly into train, validation, and test lists
    using a local RNG instance (does not mutate global random state).
    """
    rng = random.Random(seed)

    documents = list(documents)
    rng.shuffle(documents)

    train_count, validation_count, _ = _compute_split_counts(
        len(documents),
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
    )

    train_docs = documents[:train_count]
    validation_docs = documents[train_count:train_count + validation_count]
    test_docs = documents[train_count + validation_count:]

    return train_docs, validation_docs, test_docs


def _hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def drop_rejected(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove documents marked REJECTED by scripts/run_quality_pipeline.py.
    ACCEPTED and REVIEW documents are kept.
    """
    return [
        record for record in records
        if record.get("classification", {}).get("status") != "REJECTED"
    ]


def split_records(
    records: List[Dict[str, Any]],
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
    text_field: str = "text",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split JSONL document records reproducibly while preserving IDs and metadata.
    Verifies zero duplicate document texts across splits to prevent data leakage.
    """
    seen_hashes = set()
    unique_records = []
    for record in records:
        text = record.get(text_field, "") or ""
        if not text.strip():
            continue
        doc_hash = _hash_text(text)
        if doc_hash in seen_hashes:
            continue
        seen_hashes.add(doc_hash)
        unique_records.append(dict(record))

    train_recs, val_recs, test_recs = split_documents(
        unique_records,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    # Leakage verification across splits
    train_hashes = {_hash_text(r.get(text_field, "")) for r in train_recs}
    val_hashes = {_hash_text(r.get(text_field, "")) for r in val_recs}
    test_hashes = {_hash_text(r.get(text_field, "")) for r in test_recs}

    assert train_hashes.isdisjoint(val_hashes), "Data leakage between train and val!"
    assert train_hashes.isdisjoint(test_hashes), "Data leakage between train and test!"
    assert val_hashes.isdisjoint(test_hashes), "Data leakage between val and test!"

    return train_recs, val_recs, test_recs


def save_split(documents, filename, output_dir: Path = SPLITS_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    output_path.write_text(
        "\n\n".join(documents),
        encoding="utf-8"
    )
    return output_path


def save_jsonl_split(records: List[Dict[str, Any]], filename: str, output_dir: Path = SPLITS_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    with output_path.open("w", encoding="utf-8") as destination:
        for record in records:
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Split documents into reproducible train/validation/test sets."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_JSONL_INPUT,
        help="Input JSONL (DIA2) or plain text file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SPLITS_DIR,
        help="Directory to write split files.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--validation-ratio", type=float, default=VALIDATION_RATIO)
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    parser.add_argument("--prefix", type=str, default="dia2_")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(args.input)

    if args.input.suffix.lower() == ".jsonl":
        loaded = load_jsonl_records(args.input)
        records = drop_rejected(loaded)
        print(f"Rejected by quality filter: {len(loaded) - len(records)}")
        train_recs, val_recs, test_recs = split_records(
            records,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        train_path = save_jsonl_split(train_recs, f"{args.prefix}train.jsonl", args.output_dir)
        val_path = save_jsonl_split(val_recs, f"{args.prefix}validation.jsonl", args.output_dir)
        test_path = save_jsonl_split(test_recs, f"{args.prefix}test.jsonl", args.output_dir)

        print("DIA2 JSONL dataset splitting completed!")
        print(f"Input documents: {len(records)}")
        print(f"Train documents: {len(train_recs)} -> {train_path}")
        print(f"Validation documents: {len(val_recs)} -> {val_path}")
        print(f"Test documents: {len(test_recs)} -> {test_path}")
        print("Cross-split leakage check: PASSED (0 duplicates)")
    else:
        documents = load_documents(args.input)
        train_docs, validation_docs, test_docs = split_documents(
            documents,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        save_split(train_docs, "train.txt", args.output_dir)
        save_split(validation_docs, "validation.txt", args.output_dir)
        save_split(test_docs, "test.txt", args.output_dir)

        print("Dataset splitting completed!")
        print("Train documents:", len(train_docs))
        print("Validation documents:", len(validation_docs))
        print("Test documents:", len(test_docs))


if __name__ == "__main__":
    main()
