from collections import Counter
from itertools import islice
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_url


# DIA2: فحص خمسة ملفات Parquet وجمع 100 وثيقة من كل ملف.
REPO_ID = "DIA2-Arabic/DIA2-Dataset-Non-Diacritized"
SHARD_IDS = [0, 42, 85, 128, 170]
ROWS_PER_SHARD = 100
OUTPUT_PATH = Path("data/raw/dia2_500_sample.jsonl")


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    source_counts = Counter()
    shard_counts = Counter()
    seen_ids = set()

    with OUTPUT_PATH.open("w", encoding="utf-8") as output:
        for shard_id in SHARD_IDS:
            filename = f"corpus_{shard_id:04d}.parquet"
            print(f"\nفحص وجمع البيانات من: {filename}")

            url = hf_hub_url(
                repo_id=REPO_ID,
                filename=filename,
                repo_type="dataset",
            )

            dataset = load_dataset(
                "parquet",
                data_files={"train": url},
                split="train",
                streaming=True,
                token=True,
            )

            shard_total = 0
            shard_sources = Counter()

            for record in islice(dataset, ROWS_PER_SHARD):
                unique_id = record.get("unique_id")

                # تجنب تكرار الوثيقة إذا كان لها معرّف متاح.
                if unique_id is not None and unique_id in seen_ids:
                    continue
                if unique_id is not None:
                    seen_ids.add(unique_id)

                text = record.get("text", "")
                if not isinstance(text, str) or not text.strip():
                    continue

                result = {
                    "unique_id": unique_id,
                    "source": record.get("source", "UNKNOWN"),
                    "text_type": record.get("text_type", "UNKNOWN"),
                    "url": record.get("URL"),
                    "text": text,
                    "shard": filename,
                }

                output.write(json.dumps(result, ensure_ascii=False) + "\n")

                source = result["source"]
                source_counts[source] += 1
                shard_sources[source] += 1
                shard_counts[filename] += 1
                shard_total += 1
                total += 1

            print(f"عدد الوثائق المحفوظة من الملف: {shard_total}")
            print(f"المصادر: {dict(shard_sources)}")

    print("\n========== تقرير العينة ==========")
    print(f"إجمالي الوثائق المحفوظة: {total}")
    print(f"الملف الناتج: {OUTPUT_PATH}")
    print("\nالتوزيع حسب المصدر:")
    for source, count in source_counts.most_common():
        percentage = count / total * 100 if total else 0
        print(f"{source}: {count} ({percentage:.2f}%)")

    print("\nالتوزيع حسب ملف Parquet:")
    for shard, count in shard_counts.items():
        print(f"{shard}: {count}")

    if total < ROWS_PER_SHARD * len(SHARD_IDS):
        print(
            "\nتنبيه: العدد أقل من 500؛ قد تكون بعض السجلات فارغة "
            "أو مكررة أو أن أحد الملفات يحتوي على عدد أقل."
        )

    print("\nاكتملت العملية. لم يتم تعديل ملفات DIA2 السابقة.")


if __name__ == "__main__":
    main()
