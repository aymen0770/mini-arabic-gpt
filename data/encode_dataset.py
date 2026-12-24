import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, List, Tuple

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import ByteLevelBPETokenizer, BOS_ID, EOS_ID


# Default paths for the DIA2 JSONL pipeline
ARTIFACTS_DIR = PROJECT_ROOT / "tokenizer" / "artifacts"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
ENCODED_DIR = PROJECT_ROOT / "data" / "encoded"

JSONL_SPLITS = {
    "train": "dia2_train.jsonl",
    "validation": "dia2_validation.jsonl",
    "test": "dia2_test.jsonl",
}

TXT_SPLITS = {
    "train": "train.txt",
    "validation": "validation.txt",
    "test": "test.txt",
}


def _atomic_write_json(path: Path, data, indent: int | None = None) -> None:
    """Write JSON to a temporary file and atomically replace the target path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as tmp_file:
            json.dump(data, tmp_file, ensure_ascii=False, indent=indent)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_token_ids_stream(
    output_path: Path,
    documents: Iterable[str],
    tokenizer: ByteLevelBPETokenizer,
    add_bos_eos: bool = True,
    total_docs: int | None = None,
    split_name: str = "split",
    show_progress: bool = True,
) -> Tuple[int, int, int | None, int | None]:
    """
    Encode documents lazily and stream the JSON token-ID array directly into a
    temporary file, then atomically replace output_path on completion.
    Avoids keeping an entire split's token list AND JSON string in RAM at once.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    vocab_size = tokenizer.vocab_size
    doc_count = 0
    token_count = 0
    min_id: int | None = None
    max_id: int | None = None
    first_token = True
    start_time = time.perf_counter()

    progress = tqdm(
        total=total_docs,
        desc=f"Encoding {split_name}",
        unit="doc",
        disable=not show_progress,
    )

    try:
        with tmp_path.open("w", encoding="utf-8") as tmp_file:
            tmp_file.write("[")
            for doc in documents:
                if not isinstance(doc, str) or not doc.strip():
                    progress.update(1)
                    continue

                ids = tokenizer.encode(doc)
                if add_bos_eos:
                    ids = [BOS_ID] + ids + [EOS_ID]

                for token_id in ids:
                    if not (0 <= token_id < vocab_size):
                        raise ValueError(
                            f"Token ID {token_id} out of range [0, {vocab_size - 1}] "
                            f"in split '{split_name}' (doc {doc_count + 1})."
                        )
                    if min_id is None or token_id < min_id:
                        min_id = token_id
                    if max_id is None or token_id > max_id:
                        max_id = token_id

                if ids:
                    if not first_token:
                        tmp_file.write(", ")
                    tmp_file.write(", ".join(map(str, ids)))
                    first_token = False

                doc_count += 1
                token_count += len(ids)
                progress.update(1)
                progress.set_postfix(
                    tokens=f"{token_count:,}",
                    elapsed=f"{time.perf_counter() - start_time:.1f}s",
                )

            tmp_file.write("]")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, output_path)
    finally:
        progress.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return doc_count, token_count, min_id, max_id


def encode_documents(
    documents: List[str],
    tokenizer: ByteLevelBPETokenizer,
    add_bos_eos: bool = True,
) -> Tuple[List[int], int]:
    """
    Encode a list of documents into a flat list of token IDs while preserving
    document boundaries with [BOS] ... [EOS] tokens around each document.
    Validates every produced token ID against the tokenizer vocabulary size.
    """
    all_token_ids: List[int] = []
    vocab_size = tokenizer.vocab_size
    doc_count = 0

    for doc in documents:
        if not isinstance(doc, str) or not doc.strip():
            continue

        ids = tokenizer.encode(doc)
        if add_bos_eos:
            ids = [BOS_ID] + ids + [EOS_ID]

        for token_id in ids:
            if not (0 <= token_id < vocab_size):
                raise ValueError(
                    f"Token ID {token_id} out of range [0, {vocab_size - 1}]."
                )

        all_token_ids.extend(ids)
        doc_count += 1

    return all_token_ids, doc_count


def count_jsonl_documents(path: Path) -> int:
    with path.open("r", encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def iter_documents_from_jsonl(path: Path, text_field: str = "text") -> Iterable[str]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            text = record.get(text_field, "")
            if isinstance(text, str) and text.strip():
                yield text


def load_documents_from_jsonl(path: Path, text_field: str = "text") -> List[str]:
    return list(iter_documents_from_jsonl(path, text_field=text_field))


def load_documents_from_txt(path: Path) -> List[str]:
    content = path.read_text(encoding="utf-8")
    return [doc.strip() for doc in content.split("\n\n") if doc.strip()]


def encode_splits(
    splits_dir: Path = SPLITS_DIR,
    output_dir: Path = ENCODED_DIR,
    tokenizer_dir: Path = ARTIFACTS_DIR,
    input_format: str = "jsonl",
    add_bos_eos: bool = True,
    text_field: str = "text",
    show_progress: bool = True,
    resume: bool = False,
) -> dict:
    """
    Encode train, validation, and test splits into JSON token-ID files
    compatible with GPTDataset, plus a metadata.json summary.

    Uses atomic temporary writes and optional per-split resume so interrupted
    runs never leave partial files presented as final outputs or duplicate data.
    """
    tokenizer = ByteLevelBPETokenizer.load(str(tokenizer_dir))
    tokenizer.validate()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "metadata.json"

    split_map = JSONL_SPLITS if input_format == "jsonl" else TXT_SPLITS
    expected_format = "flat_token_ids_with_bos_eos" if add_bos_eos else "flat_token_ids"

    metadata = {
        "format": expected_format,
        "source_format": input_format,
        "tokenizer_dir": str(tokenizer_dir),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "bos_id": BOS_ID if add_bos_eos else None,
        "eos_id": EOS_ID if add_bos_eos else None,
        "splits": {},
    }

    if resume and meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            existing.get("format") == expected_format
            and existing.get("source_format") == input_format
            and existing.get("tokenizer_vocab_size") == tokenizer.vocab_size
        ):
            metadata["splits"] = dict(existing.get("splits", {}))
        else:
            raise ValueError(
                f"Cannot resume: existing {meta_path} configuration does not match "
                "current tokenizer/format settings."
            )

    overall_start = time.perf_counter()

    for split_name, filename in split_map.items():
        input_path = Path(splits_dir) / filename
        output_path = output_dir / f"{split_name}.json"

        if not input_path.exists():
            raise FileNotFoundError(
                f"Split file not found: {input_path}\n"
                "Generate splits first with: python data/split.py"
            )

        if resume and split_name in metadata["splits"] and output_path.exists():
            info = metadata["splits"][split_name]
            print(
                f"{split_name} ({filename}): SKIPPED (already completed: "
                f"{info['num_documents']} docs, {info['num_tokens']:,} tokens)"
            )
            continue

        split_start = time.perf_counter()
        if input_format == "jsonl":
            total_docs = count_jsonl_documents(input_path)
            documents = iter_documents_from_jsonl(input_path, text_field=text_field)
        else:
            documents = load_documents_from_txt(input_path)
            total_docs = len(documents)

        doc_count, token_count, min_id, max_id = _atomic_write_token_ids_stream(
            output_path=output_path,
            documents=documents,
            tokenizer=tokenizer,
            add_bos_eos=add_bos_eos,
            total_docs=total_docs,
            split_name=split_name,
            show_progress=show_progress,
        )
        split_elapsed = time.perf_counter() - split_start

        metadata["splits"][split_name] = {
            "source_file": str(input_path),
            "output_file": str(output_path),
            "num_documents": doc_count,
            "num_tokens": token_count,
            "min_token_id": min_id,
            "max_token_id": max_id,
            "elapsed_seconds": round(split_elapsed, 2),
        }

        # Persist metadata atomically after each completed split so --resume works safely.
        _atomic_write_json(meta_path, metadata, indent=2)

        print(f"{split_name} ({filename}):")
        print(f"  Documents: {doc_count}")
        print(f"  Tokens:    {token_count:,}")
        print(f"  Elapsed:   {split_elapsed:.2f}s")
        print(f"  Saved to:  {output_path}")

    total_elapsed = time.perf_counter() - overall_start
    print(f"\nMetadata saved to: {meta_path}")
    print(f"Total encoding elapsed: {total_elapsed:.2f}s")
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Encode dataset splits into token ID JSON files for GPTDataset."
    )
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=ENCODED_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument(
        "--format",
        choices=["jsonl", "txt"],
        default="jsonl",
        help="Input split file format (default: jsonl for DIA2).",
    )
    parser.add_argument(
        "--no-bos-eos",
        action="store_true",
        help="Disable wrapping each document with BOS and EOS tokens.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip splits already completed in metadata.json with matching settings.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    args = parser.parse_args()

    encode_splits(
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        tokenizer_dir=args.tokenizer_dir,
        input_format=args.format,
        add_bos_eos=not args.no_bos_eos,
        show_progress=not args.no_progress,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()