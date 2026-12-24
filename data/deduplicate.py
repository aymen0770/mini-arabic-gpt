"""Exact document deduplication and optional intra-document line deduplication."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def deduplicate_lines(text: str) -> Tuple[str, int]:
    """
    Remove exact duplicate non-empty lines within a single document while
    preserving line order and blank lines.
    """
    if not isinstance(text, str):
        return "", 0

    seen = set()
    result: List[str] = []
    removed_count = 0

    for line in text.splitlines():
        if not line.strip():
            result.append(line)
            continue

        if line in seen:
            removed_count += 1
            continue

        seen.add(line)
        result.append(line)

    return "\n".join(result), removed_count


def _document_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deduplicate_documents(
    records: Iterable[Dict[str, Any]],
    text_field: str = "text",
    dedup_lines: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Perform exact document-level deduplication while preserving document order
    and metadata.

    - Never removes different documents that happen to share sentences.
    - Never removes repeated lines across different documents.
    - Optionally removes exact duplicate lines within each individual document.
    """
    seen_hashes = set()
    unique_records: List[Dict[str, Any]] = []

    total_documents = 0
    duplicate_documents = 0
    removed_lines_total = 0

    for record in records:
        total_documents += 1
        out_record = dict(record)
        text = out_record.get(text_field, "")
        if not isinstance(text, str):
            text = "" if text is None else str(text)

        if dedup_lines:
            text, removed_lines = deduplicate_lines(text)
            out_record[text_field] = text
            out_record["dedup_removed_lines"] = removed_lines
            removed_lines_total += removed_lines

        doc_hash = _document_hash(text)
        if doc_hash in seen_hashes:
            duplicate_documents += 1
            continue

        seen_hashes.add(doc_hash)
        unique_records.append(out_record)

    stats = {
        "total_documents": total_documents,
        "kept_documents": len(unique_records),
        "duplicate_documents": duplicate_documents,
        "removed_lines_within_docs": removed_lines_total,
    }
    return unique_records, stats


def deduplicate_jsonl_file(
    input_path: str | Path,
    output_path: str | Path,
    text_field: str = "text",
    dedup_lines: bool = False,
) -> Dict[str, int]:
    """Deduplicate documents in a JSONL file without overwriting the input."""
    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()

    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    if src == dst:
        raise ValueError("Output path must not overwrite the input file.")

    dst.parent.mkdir(parents=True, exist_ok=True)

    with src.open("r", encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]

    unique_records, stats = deduplicate_documents(
        records,
        text_field=text_field,
        dedup_lines=dedup_lines,
    )

    with dst.open("w", encoding="utf-8") as destination:
        for record in unique_records:
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Deduplicate a JSONL corpus.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "processed" / "dia2_500_clean.jsonl",
        help="Input JSONL file path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "processed" / "dia2_500_deduplicated.jsonl",
        help="Output JSONL file path (must differ from --input).",
    )
    parser.add_argument(
        "--dedup-lines",
        action="store_true",
        help="Also remove exact duplicate non-empty lines within each document.",
    )
    args = parser.parse_args()

    stats = deduplicate_jsonl_file(
        args.input,
        args.output,
        dedup_lines=args.dedup_lines,
    )

    print("\n========== DEDUPLICATION REPORT ==========")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Output file: {args.output}")


if __name__ == "__main__":
    main()
