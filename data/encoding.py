"""Safe UTF-8 / Mojibake detection and repair utilities for Arabic text."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple


# Arabic Unicode block (standard Arabic, presentation marks, diacritics)
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

# Bytes 0xC2..0xDB decoded as Windows-1252 or Latin-1 commonly precede
# continuation bytes 0x80..0xBF (including CP1252 printable glyphs for 0x80..0x9F).
_CP1252_CONT = (
    r"\u0080-\u00bf"
    r"\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc"
    r"\u2013\u2014\u2018\u2019\u201a\u201c\u201d\u201e"
    r"\u2020\u2021\u2022\u2026\u2030\u2039\u203a\u20ac\u2122"
)

# Typical UTF-8 Arabic lead bytes (0xD8-0xDB -> Ø Ù Ú Û) and common punctuation/symbol
# lead bytes (0xC2-0xC3, 0xE2 -> Â Ã â) followed by a continuation character.
MOJIBAKE_PAIR_RE = re.compile(rf"[\u00d8\u00d9\u00da\u00db][{_CP1252_CONT}]")
DOUBLE_MOJIBAKE_RE = re.compile(
    rf"(?:\u00c3[\u0098\u0099\u009a\u009b\u0082\u0083])"
)
GENERAL_MOJIBAKE_RE = re.compile(rf"[\u00c2\u00c3\u00d8\u00d9\u00da\u00db][{_CP1252_CONT}]")


def _count_arabic(text: str) -> int:
    return len(ARABIC_CHAR_RE.findall(text))


def _count_mojibake_markers(text: str) -> int:
    return len(MOJIBAKE_PAIR_RE.findall(text)) + len(DOUBLE_MOJIBAKE_RE.findall(text))


def _count_general_markers(text: str) -> int:
    return len(GENERAL_MOJIBAKE_RE.findall(text))


def detect_mojibake(text: str) -> Dict[str, Any]:
    """
    Inspect text for likely UTF-8/Mojibake corruption without modifying it.
    """
    if not isinstance(text, str) or not text:
        return {
            "is_suspicious": False,
            "arabic_chars": 0,
            "mojibake_pairs": 0,
            "double_mojibake_pairs": 0,
            "replacement_chars": 0,
        }

    arabic_chars = _count_arabic(text)
    mojibake_pairs = len(MOJIBAKE_PAIR_RE.findall(text))
    double_pairs = len(DOUBLE_MOJIBAKE_RE.findall(text))
    replacement_chars = text.count("\ufffd")

    is_suspicious = (
        mojibake_pairs > 0
        or double_pairs > 0
        or replacement_chars > 0
    )

    return {
        "is_suspicious": is_suspicious,
        "arabic_chars": arabic_chars,
        "mojibake_pairs": mojibake_pairs,
        "double_mojibake_pairs": double_pairs,
        "replacement_chars": replacement_chars,
    }


def _try_decode_once(text: str, source_encoding: str) -> str | None:
    try:
        raw_bytes = text.encode(source_encoding, errors="strict")
        return raw_bytes.decode("utf-8", errors="strict")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None


def _is_better_arabic_candidate(original: str, candidate: str) -> bool:
    orig_arabic = _count_arabic(original)
    cand_arabic = _count_arabic(candidate)
    orig_markers = _count_mojibake_markers(original)
    cand_markers = _count_mojibake_markers(candidate)

    if cand_markers >= orig_markers and cand_arabic <= orig_arabic:
        return False

    # Reject if decoding introduced replacement chars or C0 control junk
    if candidate.count("\ufffd") > original.count("\ufffd"):
        return False

    # Strong Arabic recovery: gained Arabic chars and did not increase mojibake
    if cand_arabic > orig_arabic and cand_markers <= orig_markers:
        return True

    # Double-encoded Arabic first pass turns C3 98 -> D8 (increases single mojibake
    # while eliminating double mojibake) - handled by the multi-pass loop below.
    return False


def _repair_whole_string(text: str) -> Tuple[str, bool, str]:
    """Attempt single-pass or double-pass encoding repair on the whole string."""
    orig_stats = detect_mojibake(text)

    # Never touch text that has no suspicious mojibake markers.
    if orig_stats["mojibake_pairs"] == 0 and orig_stats["double_mojibake_pairs"] == 0:
        return text, False, "unchanged"

    # Try cp1252 first (most common on Windows), then latin-1.
    for encoding in ("cp1252", "latin-1"):
        # Single-pass check
        once = _try_decode_once(text, encoding)
        if once is not None and once != text:
            if _is_better_arabic_candidate(text, once):
                # Check if a second pass repairs even further (e.g. double encoding)
                twice = _try_decode_once(once, encoding)
                if twice is not None and _is_better_arabic_candidate(once, twice):
                    return twice, True, f"double_{encoding}_to_utf8"
                return once, True, f"{encoding}_to_utf8"

            # Handle double-encoded UTF-8 where pass 1 reveals D8/D9 pairs
            # and pass 2 reveals actual Arabic characters.
            if detect_mojibake(once)["mojibake_pairs"] > 0:
                for second_enc in ("cp1252", "latin-1"):
                    twice = _try_decode_once(once, second_enc)
                    if twice is not None and _is_better_arabic_candidate(text, twice):
                        return twice, True, f"double_{encoding}_{second_enc}_to_utf8"

    return text, False, "unrepaired"


def repair_encoding(text: str) -> Tuple[str, bool, str]:
    """
    Safely repair Mojibake Arabic text caused by UTF-8 mis-decoded as
    Windows-1252 (cp1252), Latin-1 (ISO-8859-1), or double-encoded UTF-8.

    Guarantees:
    - Already-correct Arabic text is never modified.
    - Pure English, numbers, punctuation, and empty strings are never modified.
    - Avoids double repair (stops as soon as Arabic text is recovered).
    - Never silently drops or replaces unrecoverable characters.

    Returns:
        (result_text, was_repaired, method)
    """
    if not isinstance(text, str) or not text:
        return (text if isinstance(text, str) else ""), False, "unchanged"

    stats = detect_mojibake(text)

    # Fast path: no suspicious mojibake markers at all.
    if stats["mojibake_pairs"] == 0 and stats["double_mojibake_pairs"] == 0:
        return text, False, "unchanged"

    # Try repairing the full string first (preserves spaces, punctuation, English).
    repaired, was_repaired, method = _repair_whole_string(text)
    if was_repaired:
        return repaired, True, method

    # Fallback for mixed text containing both valid Arabic and mojibake segments:
    # attempt repair only on whitespace-delimited tokens that contain mojibake markers.
    parts = re.split(r"(\s+)", text)
    any_token_repaired = False
    rebuilt = []
    for part in parts:
        if not part or part.isspace():
            rebuilt.append(part)
            continue
        part_stats = detect_mojibake(part)
        if part_stats["mojibake_pairs"] > 0 or part_stats["double_mojibake_pairs"] > 0:
            fixed_part, fixed, _ = _repair_whole_string(part)
            if fixed:
                rebuilt.append(fixed_part)
                any_token_repaired = True
                continue
        rebuilt.append(part)

    if any_token_repaired:
        return "".join(rebuilt), True, "partial_token_repair"

    return text, False, "unrepaired"


def repair_text(text: str) -> str:
    """Convenience wrapper returning only the repaired (or original) text."""
    repaired, _, _ = repair_encoding(text)
    return repaired


def repair_jsonl_file(
    input_path: str | Path,
    output_path: str | Path,
    text_field: str = "text",
) -> Dict[str, Any]:
    """
    Safely scan and repair Mojibake in a JSONL file without overwriting the input.

    Returns a summary dict with counts of total, repaired, already-valid,
    and still-suspicious records.
    """
    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()

    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    if src == dst:
        raise ValueError("Output path must not overwrite the input file.")

    dst.parent.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {
        "total_records": 0,
        "repaired_records": 0,
        "already_valid_records": 0,
        "suspicious_unrepaired_records": 0,
        "empty_records": 0,
        "methods": {},
    }

    with src.open("r", encoding="utf-8") as source, dst.open(
        "w", encoding="utf-8"
    ) as destination:
        for line in source:
            if not line.strip():
                continue

            record = json.loads(line)
            original_text = record.get(text_field, "")
            if original_text is None:
                original_text = ""

            if not original_text.strip():
                stats["empty_records"] += 1

            repaired_text, was_repaired, method = repair_encoding(original_text)
            record[text_field] = repaired_text

            stats["total_records"] += 1
            if was_repaired:
                stats["repaired_records"] += 1
                stats["methods"][method] = stats["methods"].get(method, 0) + 1
            else:
                after_stats = detect_mojibake(repaired_text)
                if after_stats["is_suspicious"]:
                    stats["suspicious_unrepaired_records"] += 1
                else:
                    stats["already_valid_records"] += 1

            destination.write(json.dumps(record, ensure_ascii=False) + "\n")

    return stats
