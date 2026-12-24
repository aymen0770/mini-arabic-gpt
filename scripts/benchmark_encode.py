"""Benchmark original (bpe.py.backup) vs optimized (bpe.py) encode()."""

import json
import sys
import time
import tracemalloc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import (
    INITIAL_VOCAB_SIZE,
    ByteLevelBPETokenizer,
    bytes_to_ids,
    merge_pair,
    text_to_bytes,
)


def original_encode(text: str, merges, merge_ranks) -> list[int]:
    """Exact original sequential encode() from tokenizer/bpe.py.backup."""
    if not text:
        return []
    sequence = bytes_to_ids(text_to_bytes(text))
    if not merges or len(sequence) < 2:
        return sequence
    while len(sequence) >= 2:
        best_pair = None
        best_rank = None
        for i in range(len(sequence) - 1):
            pair = (sequence[i], sequence[i + 1])
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        sequence = merge_pair(sequence, best_pair, INITIAL_VOCAB_SIZE + best_rank)
    return sequence


def make_text_target_bytes(seed_text: str, target_bytes: int) -> str:
    seed_bytes = len(seed_text.encode("utf-8"))
    repeats = (target_bytes // seed_bytes) + 1
    full = seed_text * repeats
    # Trim cleanly by character count to land right at/under target_bytes
    out = []
    used = 0
    for ch in full:
        cb = len(ch.encode("utf-8"))
        if used + cb > target_bytes:
            break
        out.append(ch)
        used += cb
    return "".join(out)


def run_bench(label: str, text: str, tokenizer: ByteLevelBPETokenizer, run_original: bool = True):
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))

    tracemalloc.start()
    t0 = time.perf_counter()
    opt_ids = tokenizer.encode(text)
    opt_time = time.perf_counter() - t0
    _, opt_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if run_original:
        tracemalloc.start()
        t0 = time.perf_counter()
        orig_ids = original_encode(text, tokenizer.merges, tokenizer._merge_ranks)
        orig_time = time.perf_counter() - t0
        _, orig_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert opt_ids == orig_ids, f"MISMATCH on {label}!"
        speedup = orig_time / opt_time if opt_time > 0 else float("inf")
        print(
            f"{label:<18} | chars={n_chars:>7,} | bytes={n_bytes:>9,} | "
            f"tokens={len(opt_ids):>7,} | orig={orig_time:>8.4f}s ({orig_peak/1048576:>5.2f} MB) | "
            f"opt={opt_time:>7.4f}s ({opt_peak/1048576:>5.2f} MB) | "
            f"speedup={speedup:>7.1f}x | exact=True"
        )
    else:
        print(
            f"{label:<18} | chars={n_chars:>7,} | bytes={n_bytes:>9,} | "
            f"tokens={len(opt_ids):>7,} | orig=skipped (too slow) | "
            f"opt={opt_time:>7.4f}s ({opt_peak/1048576:>5.2f} MB)"
        )


def main():
    tokenizer = ByteLevelBPETokenizer.load(str(PROJECT_ROOT / "tokenizer" / "artifacts"))
    tokenizer.validate()

    seed = (
        "تستخدم نماذج اللغة الكبيرة بنية المحولات Transformer لمعالجة النصوص العربية "
        "وتوليدها بدقة عالية، وتعتمد على آلية الانتباه الذاتي في التعلم الآلي.\n"
    )

    print(f"Tokenizer vocab_size={tokenizer.vocab_size}, num_merges={len(tokenizer.merges)}\n")

    run_bench("1 KB (synth)", make_text_target_bytes(seed, 1024), tokenizer, run_original=True)
    run_bench("10 KB (synth)", make_text_target_bytes(seed, 10 * 1024), tokenizer, run_original=True)
    run_bench("100 KB (synth)", make_text_target_bytes(seed, 100 * 1024), tokenizer, run_original=True)
    run_bench("1 MB (synth)", make_text_target_bytes(seed, 1024 * 1024), tokenizer, run_original=False)

    val_path = PROJECT_ROOT / "data" / "splits" / "dia2_validation.jsonl"
    if val_path.exists():
        with val_path.open("r", encoding="utf-8") as f:
            real_doc = json.loads(f.readline())["text"]
        run_bench("DIA2 real doc", real_doc, tokenizer, run_original=len(real_doc.encode("utf-8")) <= 100_000)


if __name__ == "__main__":
    main()
