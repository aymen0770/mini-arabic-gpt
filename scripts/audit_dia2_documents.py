
import json
import re
from pathlib import Path
from collections import Counter

INPUT_PATH = Path("data/raw/dia2_diverse_sample.jsonl")

def analyze_document(text):
    words = text.split()
    total_chars = max(len(text), 1)

    arabic_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    repeated_spaces = len(re.findall(r" {2,}", text))
    urls = len(re.findall(r"https?://\S+|www\.\S+", text))

    word_counts = Counter(words)
    unique_ratio = len(word_counts) / max(len(words), 1)

    return {
        "characters": len(text),
        "words": len(words),
        "arabic_ratio": arabic_chars / total_chars,
        "unique_word_ratio": unique_ratio,
        "repeated_spaces": repeated_spaces,
        "urls": urls,
    }


with INPUT_PATH.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file]

print("\n========== DOCUMENT QUALITY REPORT ==========")

for index, record in enumerate(records, start=1):
    text = record.get("text", "") or ""
    source = record.get("source", "UNKNOWN")

    stats = analyze_document(text)

    print(f"\nDocument #{index} | Source: {source}")
    print(f"Characters: {stats['characters']:,}")
    print(f"Words: {stats['words']:,}")
    print(f"Arabic ratio: {stats['arabic_ratio']:.2%}")
    print(f"Unique word ratio: {stats['unique_word_ratio']:.2%}")
    print(f"Repeated spaces: {stats['repeated_spaces']}")
    print(f"URLs: {stats['urls']}")

print("\n========== REPORT COMPLETED ==========")
