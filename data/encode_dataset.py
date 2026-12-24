import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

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


def load_documents_from_jsonl(path: Path, text_field: str = "text") -> List[str]:
    docs = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get(text_field, "")
            if isinstance(text, str) and text.strip():
                docs.append(text)
    return docs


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
) -> dict:
    """
    Encode train, validation, and test splits into JSON token-ID files
    compatible with GPTDataset, plus a metadata.json summary.
    """
    tokenizer = ByteLevelBPETokenizer.load(str(tokenizer_dir))
    tokenizer.validate()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_map = JSONL_SPLITS if input_format == "jsonl" else TXT_SPLITS
    metadata = {
        "format": "flat_token_ids_with_bos_eos" if add_bos_eos else "flat_token_ids",
        "source_format": input_format,
        "tokenizer_dir": str(tokenizer_dir),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "bos_id": BOS_ID if add_bos_eos else None,
        "eos_id": EOS_ID if add_bos_eos else None,
        "splits": {},
    }

    for split_name, filename in split_map.items():
        input_path = Path(splits_dir) / filename
        if not input_path.exists():
            raise FileNotFoundError(
                f"Split file not found: {input_path}\n"
                "Generate splits first with: python data/split.py"
            )

        if input_format == "jsonl":
            documents = load_documents_from_jsonl(input_path, text_field=text_field)
        else:
            documents = load_documents_from_txt(input_path)

        token_ids, doc_count = encode_documents(
            documents,
            tokenizer=tokenizer,
            add_bos_eos=add_bos_eos,
        )

        output_path = output_dir / f"{split_name}.json"
        output_path.write_text(
            json.dumps(token_ids, ensure_ascii=False),
            encoding="utf-8",
        )

        metadata["splits"][split_name] = {
            "source_file": str(input_path),
            "output_file": str(output_path),
            "num_documents": doc_count,
            "num_tokens": len(token_ids),
            "min_token_id": min(token_ids) if token_ids else None,
            "max_token_id": max(token_ids) if token_ids else None,
        }

        print(f"{split_name} ({filename}):")
        print(f"  Documents: {doc_count}")
        print(f"  Tokens:    {len(token_ids):,}")
        print(f"  Saved to:  {output_path}")

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nMetadata saved to: {meta_path}")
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
    args = parser.parse_args()

    encode_splits(
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        tokenizer_dir=args.tokenizer_dir,
        input_format=args.format,
        add_bos_eos=not args.no_bos_eos,
    )


if __name__ == "__main__":
    main()