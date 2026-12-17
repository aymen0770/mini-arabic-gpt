
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

INPUT_PATH = Path("data/raw/dia2_diverse_sample.jsonl")
N = 5
THRESHOLD = 0.05


def analyze_repetition(text):
    words = text.split()

    ngrams = [
        tuple(words[i:i + N])
        for i in range(len(words) - N + 1)
    ]

    counts = Counter(ngrams)

    repeated = {
        phrase: count
        for phrase, count in counts.items()
        if count > 1
    }

    repeated_occurrences = sum(
        count - 1 for count in repeated.values()
    )

    ratio = (
        repeated_occurrences / len(ngrams)
        if ngrams else 0
    )

    return ratio, repeated


with INPUT_PATH.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file]

groups = defaultdict(list)

for record in records:
    groups[record.get("source", "UNKNOWN")].append(record)

print("\n========== REPEATED PHRASES AUDIT ==========")

for source, documents in sorted(groups.items()):
    for index, record in enumerate(documents, start=1):
        text = record.get("text", "") or ""
        ratio, repeated = analyze_repetition(text)

        if ratio >= THRESHOLD:
            print(f"\nSource: {source}")
            print(f"Document: {index}")
            print(f"Repeated 5-gram ratio: {ratio:.2%}")
            print("Most repeated phrases:")

            top_phrases = sorted(
                repeated.items(),
                key=lambda item: item[1],
                reverse=True
            )[:5]

            for phrase, count in top_phrases:
                print(f"  {count} times: {' '.join(phrase)}")

print("\n========== AUDIT COMPLETED ==========")
