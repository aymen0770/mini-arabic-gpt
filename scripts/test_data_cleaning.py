
import json
import re
import unicodedata
from pathlib import Path

from data.clean import clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = PROJECT_ROOT / "data/raw/dia2_diverse_sample.jsonl"
CLEAN_PATH = PROJECT_ROOT / "data/processed/dia2_clean_sample.jsonl"


def test_arabic_text_is_preserved():
    text = "اللغة العربيةُ جميلة، أليس كذلك؟!"
    cleaned = clean_text(text)

    assert cleaned == text


def test_unicode_normalization():
    text = "ا\u0654"  # Alef + combining hamza
    cleaned = clean_text(text)

    assert cleaned == unicodedata.normalize("NFC", text)


def test_repeated_spaces_are_removed():
    text = "اللغة     العربية    جميلة"
    cleaned = clean_text(text)

    assert "  " not in cleaned
    assert cleaned == "اللغة العربية جميلة"


def test_line_spaces_are_removed():
    text = "  السطر الأول  \n   السطر الثاني   "
    cleaned = clean_text(text)

    assert cleaned == "السطر الأول\nالسطر الثاني"


def test_excessive_blank_lines_are_reduced():
    text = "فقرة أولى\n\n\n\nفقرة ثانية"
    cleaned = clean_text(text)

    assert "\n\n\n" not in cleaned
    assert cleaned == "فقرة أولى\n\nفقرة ثانية"


def test_cleaning_is_idempotent():
    text = "  مرحبا     بالعالم  \n\n\nنص آخر "
    cleaned_once = clean_text(text)
    cleaned_twice = clean_text(cleaned_once)

    assert cleaned_once == cleaned_twice


def test_dataset_integrity():
    with RAW_PATH.open("r", encoding="utf-8") as file:
        raw_records = [json.loads(line) for line in file]

    with CLEAN_PATH.open("r", encoding="utf-8") as file:
        clean_records = [json.loads(line) for line in file]

    assert len(raw_records) == len(clean_records)

    for raw, cleaned in zip(raw_records, clean_records):
        assert raw.keys() == cleaned.keys()

        for key in raw:
            if key == "text":
                assert cleaned[key] == clean_text(raw[key] or "")
            else:
                assert raw[key] == cleaned[key]

        assert cleaned["text"].strip() != ""

        for line in cleaned["text"].split("\n"):
            assert line == line.strip()

        assert not re.search(r" {2,}", cleaned["text"])
        assert not re.search(r"\n{3,}", cleaned["text"])
