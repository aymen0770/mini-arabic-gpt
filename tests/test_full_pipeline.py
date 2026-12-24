import json
import math
import sys
import unicodedata
from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.clean import clean_text, clean_jsonl_file
from data.dataset import GPTDataset, load_token_ids
from data.deduplicate import deduplicate_documents, deduplicate_lines
from data.encode_dataset import encode_documents, encode_splits
from data.encoding import detect_mojibake, repair_encoding, repair_jsonl_file, repair_text
from data.filtering import QualityStatus, classify_document
from data.quality import analyze_text_quality
from data.split import split_documents, split_records
from model.gpt_model import GPTModel
from tokenizer.bpe import (
    BOS_ID,
    BYTE_TOKEN_START,
    BYTE_VOCAB_SIZE,
    EOS_ID,
    INITIAL_VOCAB_SIZE,
    PAD_ID,
    UNK_ID,
    ByteLevelBPETokenizer,
    build_initial_vocab,
    bytes_to_ids,
    count_pairs,
    encode,
    merge_pair,
    save_tokenizer,
    select_best_pair,
    text_to_bytes,
    train_bpe,
    train_tokenizer_from_samples,
)
from training.checkpoint import load_checkpoint_full, save_checkpoint
from training.loss import GPTLoss
from training.optimizer import create_optimizer
from training.scheduler import create_scheduler
from training.trainer import Trainer


# ============================================================
# 1. Encoding Repair Tests
# ============================================================
class TestEncodingRepair:
    def test_valid_arabic_unchanged(self):
        text = "تستخدم نماذج اللغة الكبيرة بنية المحولات لمعالجة النصوص."
        repaired, was_repaired, method = repair_encoding(text)
        assert repaired == text
        assert was_repaired is False
        assert method == "unchanged"

    def test_mojibake_cp1252_examples_recovered(self):
        cases = {
            "ÙˆØ§Ù„Ø¬Ø§Ù†Ø¨ÙŠØ©": "والجانبية",
            "ØªØ³ØªØ®Ø¯Ù… Ù†Ù…Ø§Ø°Ø¬": "تستخدم نماذج",
        }
        for bad, expected in cases.items():
            repaired, was_repaired, method = repair_encoding(bad)
            assert repaired == expected
            assert was_repaired is True
            assert "cp1252" in method

    def test_double_encoded_arabic_recovered(self):
        original = "اللغة العربية جميلة"
        double_bad = original.encode("utf-8").decode("latin-1").encode("utf-8").decode("latin-1")
        repaired, was_repaired, method = repair_encoding(double_bad)
        assert repaired == original
        assert was_repaired is True
        assert "double" in method

    def test_no_double_repair(self):
        bad = "ØªØ³ØªØ®Ø¯Ù… Ù†Ù…Ø§Ø°Ø¬"
        once, r1, _ = repair_encoding(bad)
        twice, r2, _ = repair_encoding(once)
        assert r1 is True
        assert r2 is False
        assert once == twice == "تستخدم نماذج"

    def test_english_unchanged(self):
        text = "Transformer models use causal self-attention."
        repaired, was_repaired, _ = repair_encoding(text)
        assert repaired == text
        assert was_repaired is False

    def test_mixed_arabic_and_english_unchanged(self):
        text = "نحن نبني نموذجاً باستخدام Python و PyTorch 2.15."
        repaired, was_repaired, _ = repair_encoding(text)
        assert repaired == text
        assert was_repaired is False

    def test_mixed_mojibake_and_english_recovered(self):
        # cp1252-representable Arabic + English
        original_cp = "تستخدم نماذج Transformer مع NLP."
        corrupted_cp = original_cp.encode("utf-8").decode("cp1252")
        repaired_cp, was_repaired_cp, _ = repair_encoding(corrupted_cp)
        assert repaired_cp == original_cp
        assert was_repaired_cp is True

        # latin-1-representable Arabic + English (includes bytes undefined in cp1252 like 0x81 in 'ف')
        original_l1 = "تستخدم نماذج Transformer في NLP."
        corrupted_l1 = original_l1.encode("utf-8").decode("latin-1")
        repaired_l1, was_repaired_l1, _ = repair_encoding(corrupted_l1)
        assert repaired_l1 == original_l1
        assert was_repaired_l1 is True

    def test_partial_mojibake_alongside_valid_arabic(self):
        valid = "اللغة العربية"
        corrupted = "تستخدم".encode("utf-8").decode("cp1252")
        mixed = f"{valid} {corrupted}"
        repaired, was_repaired, _ = repair_encoding(mixed)
        assert repaired == "اللغة العربية تستخدم"
        assert was_repaired is True

    def test_numbers_and_punctuation_unchanged(self):
        text = "1234567890 !@#$%^&*() ،؛؟ . , : - (2026)"
        repaired, was_repaired, _ = repair_encoding(text)
        assert repaired == text
        assert was_repaired is False

    def test_empty_and_non_string(self):
        assert repair_encoding("") == ("", False, "unchanged")
        assert repair_encoding(None) == ("", False, "unchanged")
        assert repair_text("   ") == "   "

    def test_french_and_accented_latin_untouched(self):
        text = "Café, résumé, naïve, déjà vu, über."
        repaired, was_repaired, _ = repair_encoding(text)
        assert repaired == text
        assert was_repaired is False

    def test_detect_mojibake(self):
        assert detect_mojibake("تستخدم نماذج")["is_suspicious"] is False
        assert detect_mojibake("ØªØ³ØªØ®Ø¯Ù…")["is_suspicious"] is True
        assert detect_mojibake("abc\ufffddef")["replacement_chars"] == 1

    def test_repair_jsonl_file_preserves_source(self, tmp_path):
        src = tmp_path / "in.jsonl"
        dst = tmp_path / "out.jsonl"
        records = [
            {"unique_id": 1, "text": "تستخدم نماذج", "source": "ArWiki"},
            {"unique_id": 2, "text": "ØªØ³ØªØ®Ø¯Ù… Ù†Ù…Ø§Ø°Ø¬", "source": "mC4"},
            {"unique_id": 3, "text": "", "source": "OSCAR"},
        ]
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

        with pytest.raises(ValueError):
            repair_jsonl_file(src, src)

        stats = repair_jsonl_file(src, dst)
        assert stats["total_records"] == 3
        assert stats["repaired_records"] == 1
        assert stats["already_valid_records"] == 2
        assert stats["empty_records"] == 1

        out_records = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines()]
        assert out_records[0]["text"] == "تستخدم نماذج"
        assert out_records[1]["text"] == "تستخدم نماذج"
        assert out_records[1]["source"] == "mC4"


# ============================================================
# 2. Text Cleaning, Quality, Filtering Tests
# ============================================================
class TestCleaningAndQuality:
    def test_clean_text_requirements(self):
        raw = "\ufeff  مرحبا\x00\x07\tبالعالم!\r\n\r\n\r\n\r\nhttps://example.com  Python 123، أليس كذلك؟  "
        cleaned = clean_text(raw)
        assert "\ufeff" not in cleaned
        assert "\x00" not in cleaned
        assert "\x07" not in cleaned
        assert "\r" not in cleaned
        assert "\t" not in cleaned
        assert "\n\n\n" not in cleaned
        assert "https://example.com" in cleaned
        assert "Python 123، أليس كذلك؟" in cleaned
        assert cleaned == clean_text(cleaned)

    def test_clean_preserves_diacritics_and_nfc(self):
        text = "اللُّغَةُ العَرَبِيَّةُ جميلةٌ، ا\u0654"
        cleaned = clean_text(text)
        assert cleaned == unicodedata.normalize("NFC", text)

    def test_clean_jsonl_repairs_encoding_and_counts(self, tmp_path):
        src = tmp_path / "raw.jsonl"
        dst = tmp_path / "clean.jsonl"
        rows = [
            {"unique_id": 1, "text": "ÙˆØ§Ù„Ø¬Ø§Ù†Ø¨ÙŠØ©\x00   اختبار"},
            {"unique_id": 2, "text": "اللغة العربية ممتازة"},
        ]
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        stats = clean_jsonl_file(src, dst)
        assert stats["total_records"] == 2
        assert stats["repaired_records"] == 1
        assert stats["already_valid_records"] == 1
        out = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines()]
        assert out[0]["text"] == "والجانبية اختبار"
        assert out[1]["text"] == "اللغة العربية ممتازة"

    def test_quality_and_filtering_flags_mojibake(self):
        metrics = analyze_text_quality("ØªØ³ØªØ®Ø¯Ù… " * 40)
        assert metrics["mojibake_detected"] is True
        classification = classify_document(metrics)
        assert classification["status"] == QualityStatus.REVIEW.value
        assert "suspicious_encoding" in classification["reasons"]


# ============================================================
# 3. Deduplication Tests
# ============================================================
class TestDeduplication:
    def test_exact_document_dedup_preserves_order_and_metadata(self):
        records = [
            {"unique_id": 1, "text": "مقال أول.\nجملة مشتركة.", "source": "ArWiki"},
            {"unique_id": 2, "text": "مقال ثان.\nجملة مشتركة.", "source": "mC4"},
            {"unique_id": 3, "text": "مقال أول.\nجملة مشتركة.", "source": "OSCAR"},
        ]
        unique, stats = deduplicate_documents(records)
        assert stats["total_documents"] == 3
        assert stats["kept_documents"] == 2
        assert stats["duplicate_documents"] == 1
        assert [r["unique_id"] for r in unique] == [1, 2]
        assert unique[1]["source"] == "mC4"
        # Shared sentence across documents must NOT be removed
        assert "جملة مشتركة." in unique[0]["text"]
        assert "جملة مشتركة." in unique[1]["text"]

    def test_intra_document_line_dedup(self):
        text = "سطر أول\nسطر مكرر\n\nسطر مكرر\nسطر أخير"
        cleaned, removed = deduplicate_lines(text)
        assert removed == 1
        assert cleaned == "سطر أول\nسطر مكرر\n\nسطر أخير"

    def test_cross_doc_repeated_lines_not_removed_even_with_dedup_lines(self):
        records = [
            {"unique_id": 1, "text": "عنوان مشترك\nسطر مكرر\nسطر مكرر\nأول"},
            {"unique_id": 2, "text": "عنوان مشترك\nثان"},
        ]
        unique, stats = deduplicate_documents(records, dedup_lines=True)
        assert len(unique) == 2
        assert stats["removed_lines_within_docs"] == 1
        assert "عنوان مشترك" in unique[0]["text"]
        assert "عنوان مشترك" in unique[1]["text"]


# ============================================================
# 4. Splitting Tests
# ============================================================
class TestSplitting:
    def test_split_records_reproducible_and_no_leakage(self):
        records = [
            {"unique_id": i, "text": f"مستند رقم {i} حول اللغة العربية.", "source": "ArWiki"}
            for i in range(100)
        ]
        tr1, va1, te1 = split_records(records, 0.90, 0.05, 0.05, seed=42)
        tr2, va2, te2 = split_records(records, 0.90, 0.05, 0.05, seed=42)

        assert len(tr1) == 90
        assert len(va1) == 5
        assert len(te1) == 5
        assert tr1 == tr2 and va1 == va2 and te1 == te2

        ids_tr = {r["unique_id"] for r in tr1}
        ids_va = {r["unique_id"] for r in va1}
        ids_te = {r["unique_id"] for r in te1}
        assert ids_tr.isdisjoint(ids_va)
        assert ids_tr.isdisjoint(ids_te)
        assert ids_va.isdisjoint(ids_te)
        assert tr1[0]["source"] == "ArWiki"

    def test_split_deduplicates_before_splitting(self):
        records = [
            {"unique_id": i, "text": f"وثيقة فريدة {i}"} for i in range(10)
        ] + [{"unique_id": 999, "text": "وثيقة فريدة 0"}]
        tr, va, te = split_records(records, seed=42)
        assert len(tr) + len(va) + len(te) == 10

    def test_split_rejects_invalid_ratios(self):
        with pytest.raises(ValueError):
            split_documents(["a", "b", "c", "d"], train_ratio=0.5, validation_ratio=0.2, test_ratio=0.2)


# ============================================================
# 5. Tokenizer Tests
# ============================================================
class TestTokenizer:
    def _build_small_tokenizer(self):
        samples = [
            "اللغة العربية لغة جميلة وغنية بالمفردات.",
            "تستخدم نماذج اللغة الكبيرة بنية المحولات Transformer.",
            "نحن نبني نموذجاً لغوياً باستخدام Python و PyTorch.",
            "مرحباً بالعالم! 😊 2026، أليس كذلك؟",
        ] * 5
        vocab, merges = train_tokenizer_from_samples(
            samples, target_vocab_size=320, min_frequency=2, show_progress=False
        )
        return ByteLevelBPETokenizer(vocab=vocab, merges=merges)

    def test_special_tokens_and_byte_tokens(self):
        tok = self._build_small_tokenizer()
        tok.validate()
        assert tok.pad_id == PAD_ID == 0
        assert tok.unk_id == UNK_ID == 1
        assert tok.bos_id == BOS_ID == 2
        assert tok.eos_id == EOS_ID == 3
        assert tok.vocab[BYTE_TOKEN_START] == b"\x00"
        assert tok.vocab[BYTE_TOKEN_START + BYTE_VOCAB_SIZE - 1] == b"\xff"
        assert tok.vocab_size == INITIAL_VOCAB_SIZE + len(tok.merges)

    def test_round_trip_diverse_text(self):
        tok = self._build_small_tokenizer()
        cases = [
            "",
            "اللغة العربية من أقدم اللغات الحية.",
            "English text with numbers 123456.",
            "مختلط Arabic و English 2026!",
            "التَّشْكِيلُ العَرَبِيُّ، وَالتَّنْوِينُ؛ هَلْ يُحْفَظُ؟",
            "Emojis: 🚀😊📚✨",
        ]
        for text in cases:
            ids = tok.encode(text)
            assert all(0 <= tid < tok.vocab_size for tid in ids)
            assert tok.decode(ids) == text

    def test_fast_encode_matches_naive_sequential(self):
        tok = self._build_small_tokenizer()
        text = "تستخدم نماذج اللغة العربية Python و PyTorch 😊"

        # Naive sequential reference implementation
        seq = [BYTE_TOKEN_START + b for b in text.encode("utf-8")]
        for rank, pair in enumerate(tok.merges):
            seq = merge_pair(seq, pair, INITIAL_VOCAB_SIZE + rank)

        assert tok.encode(text) == seq

    def test_save_and_load_consistency(self, tmp_path):
        tok = self._build_small_tokenizer()
        tok.save(str(tmp_path))
        loaded = ByteLevelBPETokenizer.load(str(tmp_path))
        loaded.validate()
        assert loaded.vocab_size == tok.vocab_size
        assert loaded.merges == tok.merges
        sample = "اختبار حفظ واسترجاع الرموز"
        assert loaded.encode(sample) == tok.encode(sample)

    @staticmethod
    def _naive_train_bpe(sequences, vocab, target_vocab_size, min_frequency=2):
        seqs = [seq.copy() for seq in sequences]
        merges = []
        while len(vocab) < target_vocab_size:
            pair_counts = count_pairs(seqs)
            best_pair = select_best_pair(pair_counts)
            if best_pair is None or pair_counts[best_pair] < min_frequency:
                break
            new_id = max(vocab) + 1
            vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
            seqs = [merge_pair(s, best_pair, new_id) for s in seqs]
            merges.append(best_pair)
        return vocab, merges

    def test_optimized_bpe_matches_naive_reference(self):
        samples = [
            "اللغة العربية لغة جميلة وغنية بالمفردات والتراكيب.",
            "تستخدم نماذج اللغة الكبيرة بنية المحولات Transformer.",
            "نحن نبني نموذجاً لغوياً باستخدام Python و PyTorch 2.15.",
            "أهلاً وسهلاً بكم في اختبار الرموز المتكررة والمتداخلة!",
            "aaaaa bbbbb ababa babab aabbaa",
        ] * 3
        sequences = [bytes_to_ids(text_to_bytes(s)) for s in samples]

        for min_freq in (1, 2, 4, 10):
            opt_vocab, opt_merges = train_bpe(
                sequences, build_initial_vocab(), target_vocab_size=340, min_frequency=min_freq
            )
            ref_vocab, ref_merges = self._naive_train_bpe(
                sequences, build_initial_vocab(), target_vocab_size=340, min_frequency=min_freq
            )
            assert opt_merges == ref_merges
            assert opt_vocab == ref_vocab

    def test_deterministic_tie_breaking(self):
        # Pairs (60, 61) and (50, 51) each appear 3 times -> (50, 51) must win
        sequences = [[60, 61, 50, 51], [60, 61, 50, 51], [60, 61, 50, 51]]
        opt_vocab, opt_merges = train_bpe(
            sequences, build_initial_vocab(), target_vocab_size=263, min_frequency=2
        )
        ref_vocab, ref_merges = self._naive_train_bpe(
            sequences, build_initial_vocab(), target_vocab_size=263, min_frequency=2
        )
        assert opt_merges == ref_merges
        assert opt_merges[0] == (50, 51)
        assert opt_vocab == ref_vocab

    def test_overlapping_pairs_left_to_right(self):
        # [A, A, A] repeated -> (A, A) merges left-to-right leaving [new, A]
        a, b = 70, 71
        sequences = [
            [a, a, a],
            [a, a, a],
            [a, a, a, a],
            [a, a, a, a, a],
            [a, b, a, a, a, b],
            [a, b, a, b, a, b],
        ]
        opt_vocab, opt_merges = train_bpe(
            sequences, build_initial_vocab(), target_vocab_size=270, min_frequency=2
        )
        ref_vocab, ref_merges = self._naive_train_bpe(
            sequences, build_initial_vocab(), target_vocab_size=270, min_frequency=2
        )
        assert opt_merges == ref_merges
        assert opt_vocab == ref_vocab

    def test_weighted_duplicate_sequences(self):
        seq_a = [80, 81, 82, 83]
        seq_b = [84, 85, 86, 87]
        # Repeat seq_a 7 times and seq_b 3 times -> seq_a pairs must win with exact weights
        sequences = [seq_a] * 7 + [seq_b] * 3 + [[80, 81, 81, 81]] * 4
        opt_vocab, opt_merges = train_bpe(
            sequences, build_initial_vocab(), target_vocab_size=272, min_frequency=2
        )
        ref_vocab, ref_merges = self._naive_train_bpe(
            sequences, build_initial_vocab(), target_vocab_size=272, min_frequency=2
        )
        assert opt_merges == ref_merges
        assert opt_vocab == ref_vocab
        # (80, 81) appears 7 + 4 = 11 times -> must be first merge
        assert opt_merges[0] == (80, 81)

    def test_bpe_overflow_guards(self):
        # Negative token ID must fail compact uint32 guard
        with pytest.raises(OverflowError):
            train_bpe([[-1, 10]], build_initial_vocab(), target_vocab_size=262, min_frequency=1)
        # Token ID > uint32 max must fail
        with pytest.raises(OverflowError):
            train_bpe([[5_000_000_000, 10]], build_initial_vocab(), target_vocab_size=262, min_frequency=1)
        # Target vocab exceeding uint32 max must fail
        with pytest.raises(OverflowError):
            train_bpe([[10, 11]], build_initial_vocab(), target_vocab_size=5_000_000_000, min_frequency=1)

    def test_empty_and_short_sequences(self):
        for sequences in ([], [[]], [[10]], [[], [10], [20]]):
            opt_vocab, opt_merges = train_bpe(
                sequences, build_initial_vocab(), target_vocab_size=280, min_frequency=1
            )
            assert opt_merges == []
            assert len(opt_vocab) == INITIAL_VOCAB_SIZE


# ============================================================
# 6. Encoded Dataset & GPTDataset Tests
# ============================================================
class TestEncodedDatasetAndGPTDataset:
    def test_encode_splits_adds_bos_eos_and_metadata(self, tmp_path):
        tok_dir = tmp_path / "tok"
        splits_dir = tmp_path / "splits"
        out_dir = tmp_path / "encoded"
        splits_dir.mkdir()

        vocab, merges = train_tokenizer_from_samples(
            ["اللغة العربية جميلة " * 10], target_vocab_size=280, min_frequency=2, show_progress=False
        )
        save_tokenizer(vocab, merges, str(tok_dir))

        for name in ("train", "validation", "test"):
            recs = [{"unique_id": 1, "text": "اللغة العربية جميلة"}, {"unique_id": 2, "text": "نص ثان"}]
            (splits_dir / f"dia2_{name}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
            )

        meta = encode_splits(splits_dir=splits_dir, output_dir=out_dir, tokenizer_dir=tok_dir)
        assert meta["tokenizer_vocab_size"] == len(vocab)
        train_ids = load_token_ids(out_dir / "train.json")
        assert train_ids[0] == BOS_ID
        assert train_ids[-1] == EOS_ID
        assert train_ids.count(BOS_ID) == 2
        assert train_ids.count(EOS_ID) == 2

    def test_gpt_dataset_indexing_and_validation(self):
        tokens = list(range(10, 30))
        ds = GPTDataset(tokens, context_length=5, vocab_size=50)
        assert len(ds) == 15
        x, y = ds[0]
        assert x.shape == (5,) and y.shape == (5,)
        assert torch.equal(x[1:], y[:-1])
        assert y[-1].item() == tokens[5]

        with pytest.raises(ValueError):
            GPTDataset(tokens[:5], context_length=5)
        with pytest.raises(ValueError):
            GPTDataset(tokens, context_length=5, vocab_size=20)


# ============================================================
# 7. Model Architecture Tests
# ============================================================
class TestModelArchitecture:
    def test_target_architecture_shapes_params_and_unshared_weights(self):
        model = GPTModel(
            vocab_size=8192,
            max_length=256,
            embedding_dim=320,
            num_heads=4,
            num_layers=4,
            hidden_dim=1280,
            dropout=0.1,
        )
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params == 10_265_472
        # Untied LM head
        assert model.lm_head.weight is not model.token_embedding.token_embedding.embedding.weight

        x = torch.randint(0, 8192, (2, 32))
        logits = model(x)
        assert logits.shape == (2, 32, 8192)
        assert torch.isfinite(logits).all()

        with pytest.raises(ValueError):
            model(torch.randint(0, 8192, (1, 257)))

    def test_causal_mask_prevents_future_leakage(self):
        torch.manual_seed(0)
        model = GPTModel(
            vocab_size=128, max_length=32, embedding_dim=64, num_heads=4, num_layers=2, hidden_dim=128, dropout=0.0
        )
        model.eval()
        x1 = torch.randint(0, 128, (1, 16))
        x2 = x1.clone()
        x2[0, 8:] = (x2[0, 8:] + 1) % 128

        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)

        assert torch.allclose(y1[0, :8], y2[0, :8], atol=1e-6)
        assert not torch.allclose(y1[0, 8:], y2[0, 8:], atol=1e-4)


# ============================================================
# 8. Training Infrastructure Tests
# ============================================================
class TestTrainingInfrastructure:
    def _tiny_model(self, vocab_size=64, ctx=8):
        return GPTModel(
            vocab_size=vocab_size, max_length=ctx, embedding_dim=32, num_heads=2, num_layers=1, hidden_dim=64, dropout=0.0
        )

    def test_optimizer_and_scheduler_and_loss(self):
        model = self._tiny_model()
        opt = create_optimizer(model)
        assert opt.param_groups[0]["lr"] == 3e-4
        assert opt.param_groups[0]["betas"] == (0.9, 0.95)
        assert opt.param_groups[0]["eps"] == 1e-8
        assert opt.param_groups[0]["weight_decay"] == 0.1
        assert opt.param_groups[1]["weight_decay"] == 0.0

        sched = create_scheduler(opt, total_steps=20, warmup_ratio=0.1, max_lr=3e-4, min_lr=3e-5)
        lrs = []
        for _ in range(20):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        assert math.isclose(lrs[-1], 3e-5, rel_tol=1e-6)

        loss_fn = GPTLoss(ignore_index=PAD_ID)
        logits = torch.randn(2, 4, 64, requires_grad=True)
        targets = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]])
        loss = loss_fn(logits, targets)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None

    def test_gradient_accumulation_math_exact_with_incomplete_final_group(self):
        torch.manual_seed(123)
        # 5 samples with batch_size=2 -> batches of sizes [2, 2, 1]
        xs = torch.randint(0, 64, (5, 8))
        ys = torch.randint(0, 64, (5, 8))

        # Reference: single full-batch gradient on all 5 samples
        ref_model = self._tiny_model()
        ref_model.train()
        ref_loss = GPTLoss()(ref_model(xs), ys)
        ref_loss.backward()
        ref_grads = [p.grad.clone() for p in ref_model.parameters()]

        # Accumulated: batch_size=2, grad_accum=3 (covers all 3 batches [2, 2, 1] in one group)
        acc_model = self._tiny_model()
        acc_model.load_state_dict(ref_model.state_dict())
        acc_model.train()
        loader = DataLoader(TensorDataset(xs, ys), batch_size=2, shuffle=False)
        criterion = GPTLoss()
        group = list(loader)
        group_tokens = sum(t.numel() for _, t in group)
        for bx, by in group:
            loss = criterion(acc_model(bx), by)
            (loss * (by.numel() / group_tokens)).backward()

        for rg, ag in zip(ref_grads, [p.grad for p in acc_model.parameters()]):
            assert torch.allclose(rg, ag, atol=1e-5, rtol=1e-4)

    def test_trainer_fp16_and_checkpoint_resume(self, tmp_path):
        torch.manual_seed(42)
        vocab_size, ctx = 64, 16
        train_ds = GPTDataset(torch.randint(0, vocab_size, (60,)), context_length=ctx, vocab_size=vocab_size)
        val_ds = GPTDataset(torch.randint(0, vocab_size, (32,)), context_length=ctx, vocab_size=vocab_size)
        train_loader = DataLoader(train_ds, batch_size=4, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

        cfg = {
            "epochs": 2,
            "gradient_accumulation_steps": 3,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "warmup_ratio": 0.1,
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "precision": "fp16",
            "log_interval": 2,
            "save_interval": 0,
            "checkpoint_dir": str(tmp_path / "ckpts"),
        }

        m1 = self._tiny_model(vocab_size, ctx)
        t1 = Trainer(m1, train_loader, val_loader, cfg)
        t1.epochs = 1
        h1 = t1.fit()
        assert len(h1["train_loss"]) == 1
        assert math.isfinite(h1["train_loss"][0])
        assert t1.global_step == t1.steps_per_epoch

        # Restore into a fresh model/trainer and resume epoch 2
        m2 = self._tiny_model(vocab_size, ctx)
        t2 = Trainer(m2, train_loader, val_loader, cfg)
        state = load_checkpoint_full(
            tmp_path / "ckpts" / "epoch_1.pt",
            t2.model,
            t2.optimizer,
            t2.scheduler,
            t2.scaler,
            t2.device,
        )
        assert state["epoch"] == 0
        assert state["global_step"] == t1.global_step
        assert t2.scheduler.last_epoch == t1.scheduler.last_epoch

        lr_before_resume = t2.optimizer.param_groups[0]["lr"]
        h2 = t2.fit(
            start_epoch=state["epoch"] + 1,
            history=state["history"],
            global_step=state["global_step"],
        )
        assert len(h2["train_loss"]) == 2
        assert t2.global_step == t1.global_step + t2.steps_per_epoch
        # Scheduler did not restart to initial warmup LR
        assert t2.optimizer.param_groups[0]["lr"] != lr_before_resume or t2.total_steps == 2

    def test_trainer_rejects_invalid_config_and_empty_loader(self):
        model = self._tiny_model()
        empty_loader = DataLoader(TensorDataset(torch.empty(0, 8, dtype=torch.long), torch.empty(0, 8, dtype=torch.long)))
        valid_loader = DataLoader(TensorDataset(torch.randint(0, 64, (4, 8)), torch.randint(0, 64, (4, 8))), batch_size=2)
        base_cfg = {
            "epochs": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "warmup_ratio": 0.1,
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "precision": "fp16",
        }
        with pytest.raises(ValueError):
            Trainer(model, empty_loader, valid_loader, base_cfg)
        with pytest.raises(ValueError):
            Trainer(model, valid_loader, empty_loader, base_cfg)
        with pytest.raises(ValueError):
            Trainer(model, valid_loader, valid_loader, {**base_cfg, "gradient_accumulation_steps": 0})
        with pytest.raises(ValueError):
            Trainer(model, valid_loader, valid_loader, {**base_cfg, "precision": "int8"})

    def test_yaml_configs_are_consistent(self):
        model_cfg = yaml.safe_load((PROJECT_ROOT / "configs/model.yaml").read_text(encoding="utf-8"))["model"]
        tok_cfg = yaml.safe_load((PROJECT_ROOT / "configs/tokenizer.yaml").read_text(encoding="utf-8"))["tokenizer"]
        train_full = yaml.safe_load((PROJECT_ROOT / "configs/training.yaml").read_text(encoding="utf-8"))

        assert model_cfg["vocab_size"] == tok_cfg["vocab_size"] == 8192
        assert model_cfg["max_length"] == 256
        assert train_full["data"]["train_path"] == "data/encoded/train.json"
        assert train_full["data"]["validation_path"] == "data/encoded/validation.json"
        assert train_full["training"]["betas"] == [0.9, 0.95]
        assert train_full["training"]["eps"] == 1e-8
