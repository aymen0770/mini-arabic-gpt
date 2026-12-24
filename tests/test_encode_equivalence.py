"""Independent equivalence tests comparing optimized encode() against the
original sequential Byte-Level BPE reference implementation."""

import json
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import (
    INITIAL_VOCAB_SIZE,
    ByteLevelBPETokenizer,
    bytes_to_ids,
    encode,
    merge_pair,
    text_to_bytes,
)

ARTIFACTS_DIR = PROJECT_ROOT / "tokenizer" / "artifacts"


def reference_encode(text: str, merges: list[tuple[int, int]]) -> list[int]:
    """Independent reference matching the original bpe.py.backup algorithm:
    1) Find lowest-ranked pair currently present.
    2) Merge ALL non-overlapping occurrences left-to-right.
    3) Repeat until no mergeable pair remains.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return []
    sequence = bytes_to_ids(text_to_bytes(text))
    if not merges or len(sequence) < 2:
        return sequence
    merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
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


@pytest.fixture(scope="module")
def tokenizer():
    tok = ByteLevelBPETokenizer.load(str(ARTIFACTS_DIR))
    tok.validate()
    return tok


class TestEncodeEquivalence:
    def test_diverse_texts_exact_token_ids(self, tokenizer):
        cases = [
            "",
            "a",
            "أ",
            "مرحباً بالعالم",
            "اللغة العربية من أقدم اللغات الحية، وتمتاز بنظام لغوي غني ومفردات واسعة.",
            "اللُّغَةُ العَرَبِيَّةُ الفُصْحَى وَالتَّشْكِيلُ التَّامُّ، هَلْ يُحْفَظُ؟",
            "The quick brown fox jumps over the lazy dog.",
            "0123456789 !@#$%^&*()_+-=[]{}|;':\",./<>? ،؛؟ «»",
            "Emojis: 😀 🚀 📚 ✨ 🧠 🇸🇦",
            "نحن نبني نموذجاً لغوياً صغيراً باستخدام Python 3.11 و PyTorch 2.15!",
            "   \t\n  متعدد\n\nالأسطر   ",
            "والجانبية تستخدم نماذج اللغة الكبيرة بنية المحولات Transformer.",
        ]
        for text in cases:
            opt_ids = tokenizer.encode(text)
            ref_ids = reference_encode(text, tokenizer.merges)
            assert opt_ids == ref_ids, f"Mismatch for {text!r}"
            assert all(0 <= tid < tokenizer.vocab_size for tid in opt_ids)
            assert tokenizer.decode(opt_ids) == text

    def test_long_arabic_text_exact_match(self, tokenizer):
        base = (
            "تستخدم نماذج اللغة الكبيرة بنية المحولات Transformer لمعالجة النصوص "
            "وتوليدها بدقة عالية، وتعتمد على آلية الانتباه الذاتي. "
        )
        long_text = base * 25
        opt_ids = tokenizer.encode(long_text)
        ref_ids = reference_encode(long_text, tokenizer.merges)
        assert opt_ids == ref_ids
        assert tokenizer.decode(opt_ids) == long_text

    def test_overlapping_and_repeated_sequences(self, tokenizer):
        cases = [
            "ا" * 3,
            "ا" * 4,
            "ا" * 5,
            "ا" * 50,
            "ل" * 30,
            "ال" * 40,
            "أب" * 25,
            "ab" * 30,
            "aaa" * 15,
            "   " * 20,
            "\n" * 25,
        ]
        for text in cases:
            opt_ids = tokenizer.encode(text)
            ref_ids = reference_encode(text, tokenizer.merges)
            assert opt_ids == ref_ids, f"Mismatch for repeated pattern len={len(text)}"
            assert tokenizer.decode(opt_ids) == text

    def test_synthetic_overlapping_merges(self):
        # Synthetic A, A -> M0; M0, A -> M1; A, B -> M2; M2, M2 -> M3
        a, b = 4 + ord("a"), 4 + ord("b")
        m0 = INITIAL_VOCAB_SIZE
        m2 = INITIAL_VOCAB_SIZE + 2
        merges = [
            (a, a),
            (m0, a),
            (a, b),
            (m2, m2),
        ]
        for s in ["aaa", "aaaa", "aaaaa", "aaaaaa", "abab", "ababab", "aaabaaab", "bababaa"]:
            assert encode(s, merges) == reference_encode(s, merges), f"Failed on {s!r}"

    def test_randomized_strings_fixed_seed(self, tokenizer):
        rng = random.Random(20261224)
        alphabet = list(
            "ابتثجحخدذرزسشصضطظعغفقكلمنهويءأإآةىَُِّْ "
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789.,!?،؛؟-\n"
            "😀🚀📚"
        )
        for _ in range(40):
            length = rng.randint(0, 120)
            text = "".join(rng.choices(alphabet, k=length))
            opt_ids = tokenizer.encode(text)
            ref_ids = reference_encode(text, tokenizer.merges)
            assert opt_ids == ref_ids, f"Random mismatch on len={length}"
            assert all(0 <= tid < tokenizer.vocab_size for tid in opt_ids)
            assert tokenizer.decode(opt_ids) == text

    def test_real_dia2_snippet_exact_match(self, tokenizer):
        val_path = PROJECT_ROOT / "data" / "splits" / "dia2_validation.jsonl"
        if not val_path.exists():
            pytest.skip("DIA2 validation split not present")
        with val_path.open("r", encoding="utf-8") as f:
            rec = json.loads(f.readline())
        snippet = rec["text"][:2000]
        opt_ids = tokenizer.encode(snippet)
        ref_ids = reference_encode(snippet, tokenizer.merges)
        assert opt_ids == ref_ids
        assert tokenizer.decode(opt_ids) == snippet

    def test_save_load_consistency_8192(self, tokenizer, tmp_path):
        assert tokenizer.vocab_size == 8192
        assert len(tokenizer.merges) == 7932
        tokenizer.save(str(tmp_path))
        reloaded = ByteLevelBPETokenizer.load(str(tmp_path))
        reloaded.validate()
        assert reloaded.vocab_size == 8192
        assert reloaded.merges == tokenizer.merges
        sample = "اختبار حفظ واسترجاع نموذج BPE العربي 2026!"
        assert reloaded.encode(sample) == tokenizer.encode(sample)
        assert reloaded.decode(reloaded.encode(sample)) == sample
