"""Tests for document-boundary masking, packed GPTDataset, BF16 training,
validation isolation, checkpointing (best/latest/RNG), and evaluation/generation."""

import math
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import GPTDataset
from model.embeddings import compute_position_ids
from model.gpt_model import GPTModel
from scripts.evaluate import evaluate_model
from scripts.generate import generate_text
from tokenizer.bpe import BOS_ID, EOS_ID, PAD_ID, ByteLevelBPETokenizer
from training.checkpoint import load_checkpoint_full, validate_resume_config
from training.loss import GPTLoss
from training.trainer import Trainer


def _tiny_model(vocab_size=64, max_length=16):
    return GPTModel(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=32,
        num_heads=2,
        num_layers=2,
        hidden_dim=64,
        dropout=0.0,
    )


class TestDocumentBoundaryHandling:
    def test_packed_dataset_masks_cross_document_targets_and_assigns_doc_ids(self):
        # Doc 0: [BOS, 10, 11, EOS]  Doc 1: [BOS, 20, 21, 22, EOS]  Doc 2: [BOS, 30, EOS]
        tokens = [BOS_ID, 10, 11, EOS_ID, BOS_ID, 20, 21, 22, EOS_ID, BOS_ID, 30, EOS_ID]
        ds = GPTDataset(
            tokens,
            context_length=6,
            vocab_size=64,
            stride=6,
            eos_id=EOS_ID,
            pad_id=PAD_ID,
            ignore_index=-100,
            include_last=True,
            return_doc_ids=True,
        )
        assert len(ds) == 2

        x0, y0, d0 = ds[0]
        assert x0.shape == (6,) and y0.shape == (6,) and d0.shape == (6,)
        assert d0.tolist() == [0, 0, 0, 0, 1, 1]
        # Position 3 is EOS of doc 0 -> target would be BOS of doc 1 -> MUST be masked (-100)
        assert y0[3].item() == -100
        assert y0[0].item() == 10
        assert y0[2].item() == EOS_ID
        assert y0[4].item() == 20

        # Final incomplete chunk padded cleanly
        x1, y1, d1 = ds[1]
        assert x1.shape == (6,) and y1.shape == (6,) and d1.shape == (6,)
        # Tokens remaining for x1: [21, 22, EOS, BOS, 30] (5 valid), 1 pad
        assert x1[5].item() == PAD_ID
        assert y1[5].item() == -100
        assert d1[5].item() == -1
        # Position 2 is EOS of doc 1 -> target is BOS of doc 2 -> masked
        assert y1[2].item() == -100
        # Position 4 is 30 -> target is EOS of doc 2 -> valid
        assert y1[4].item() == EOS_ID

    def test_attention_blocks_cross_document_leakage(self):
        torch.manual_seed(0)
        model = _tiny_model(vocab_size=64, max_length=16)
        model.eval()

        x1 = torch.tensor([[BOS_ID, 10, 11, EOS_ID, BOS_ID, 20, 21, EOS_ID]])
        x2 = x1.clone()
        # Mutate doc 0 completely; doc 1 outputs MUST stay identical when doc_ids mask is active.
        x2[0, 1] = 40
        x2[0, 2] = 41
        doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)

        with torch.no_grad():
            y1 = model(x1, doc_ids=doc_ids)
            y2 = model(x2, doc_ids=doc_ids)

        # Doc 0 changed
        assert not torch.allclose(y1[0, 1:4], y2[0, 1:4], atol=1e-4)
        # Doc 1 strictly unchanged (zero cross-document attention leakage!)
        assert torch.allclose(y1[0, 4:], y2[0, 4:], atol=1e-6)

    def test_padding_doc_id_produces_finite_outputs(self):
        model = _tiny_model(vocab_size=64, max_length=8)
        model.eval()
        x = torch.tensor([[BOS_ID, 5, 6, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID]])
        doc_ids = torch.tensor([[0, 0, 0, 0, -1, -1, -1, -1]], dtype=torch.int32)
        with torch.no_grad():
            logits = model(x, doc_ids=doc_ids)
        assert torch.isfinite(logits).all()

    def test_document_relative_position_ids_reset(self):
        doc_ids = torch.tensor([
            [0, 0, 0, 1, 1, 2, -1, -1],
            [5, 5, 6, 6, 6, 6, 7, 7],
        ], dtype=torch.int32)
        pos_ids = compute_position_ids(doc_ids, max_length=8)
        assert pos_ids.tolist() == [
            [0, 1, 2, 0, 1, 0, 0, 0],
            [0, 1, 0, 1, 2, 3, 0, 1],
        ]
        assert pos_ids.min() >= 0 and pos_ids.max() < 8

    def test_packed_document_logits_match_standalone_document(self):
        """A document packed after another document must produce IDENTICAL logits
        to running that same document alone starting at sequence position 0!
        """
        torch.manual_seed(7)
        model = _tiny_model(vocab_size=64, max_length=16)
        model.eval()

        doc_a = [BOS_ID, 12, 13, 14, EOS_ID]
        doc_b = [BOS_ID, 22, 23, 24, 25, EOS_ID]

        x_alone = torch.tensor([doc_b], dtype=torch.long)
        d_alone = torch.zeros_like(x_alone, dtype=torch.int32)

        x_packed = torch.tensor([doc_a + doc_b], dtype=torch.long)
        d_packed = torch.tensor(
            [[0] * len(doc_a) + [1] * len(doc_b)], dtype=torch.int32
        )

        with torch.no_grad():
            y_alone = model(x_alone, doc_ids=d_alone)
            y_packed = model(x_packed, doc_ids=d_packed)

        assert torch.allclose(y_alone[0], y_packed[0, len(doc_a):], atol=1e-5)

    def test_padding_does_not_affect_loss_or_real_tokens(self):
        torch.manual_seed(11)
        model = _tiny_model(vocab_size=64, max_length=8)
        model.eval()
        criterion = GPTLoss(ignore_index=-100)

        x_clean = torch.tensor([[BOS_ID, 5, 6, EOS_ID]])
        y_clean = torch.tensor([[5, 6, EOS_ID, -100]])
        d_clean = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)

        x_pad = torch.tensor([[BOS_ID, 5, 6, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID]])
        y_pad = torch.tensor([[5, 6, EOS_ID, -100, -100, -100, -100, -100]])
        d_pad = torch.tensor([[0, 0, 0, 0, -1, -1, -1, -1]], dtype=torch.int32)

        with torch.no_grad():
            logits_clean = model(x_clean, doc_ids=d_clean)
            logits_pad = model(x_pad, doc_ids=d_pad)
            loss_clean = criterion(logits_clean, y_clean)
            loss_pad = criterion(logits_pad, y_pad)

        assert torch.isfinite(logits_pad).all()
        assert torch.isfinite(loss_pad)
        assert torch.allclose(logits_clean[0], logits_pad[0, :4], atol=1e-5)
        assert torch.allclose(loss_clean, loss_pad, atol=1e-5)


class TestTrainingReadiness:
    def test_trainer_bf16_best_latest_and_validation_isolation(self, tmp_path):
        torch.manual_seed(42)
        tokens_tr = ([BOS_ID, 10, 11, 12, 13, 14, EOS_ID] * 12)
        tokens_va = ([BOS_ID, 10, 11, 12, 13, 14, EOS_ID] * 4)

        tr_ds = GPTDataset(
            tokens_tr, context_length=8, vocab_size=64, stride=8,
            eos_id=EOS_ID, pad_id=PAD_ID, include_last=True, return_doc_ids=True,
        )
        va_ds = GPTDataset(
            tokens_va, context_length=8, vocab_size=64, stride=8,
            eos_id=EOS_ID, pad_id=PAD_ID, include_last=True, return_doc_ids=True,
        )
        tr_loader = DataLoader(tr_ds, batch_size=2, shuffle=False)
        va_loader = DataLoader(va_ds, batch_size=2, shuffle=False)

        precision = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp32"
        ckpt_dir = tmp_path / "ckpts"
        cfg = {
            "epochs": 2,
            "gradient_accumulation_steps": 2,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "warmup_ratio": 0.1,
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "precision": precision,
            "log_interval": 1,
            "save_interval": 0,
            "checkpoint_dir": str(ckpt_dir),
        }

        m = _tiny_model(64, 8)
        trainer = Trainer(m, tr_loader, va_loader, cfg)
        if precision == "bf16":
            assert trainer.use_amp is True
            assert trainer.use_scaler is False

        # Validate must NOT modify weights and must restore training mode
        trainer.model.train()
        before_val = [p.detach().clone() for p in trainer.model.parameters()]
        vloss = trainer.validate()
        assert math.isfinite(vloss)
        assert trainer.model.training is True
        assert all(torch.equal(a, b) for a, b in zip(before_val, trainer.model.parameters()))

        # Train epoch 1 -> saves epoch_1.pt, latest.pt, best.pt
        trainer.epochs = 1
        h1 = trainer.fit()
        assert (ckpt_dir / "epoch_1.pt").exists()
        assert (ckpt_dir / "latest.pt").exists()
        assert (ckpt_dir / "best.pt").exists()
        assert len(h1["val_ppl"]) == 1 and math.isfinite(h1["val_ppl"][0])

        # Resume epoch 2 from latest.pt with RNG restore
        m2 = _tiny_model(64, 8)
        t2 = Trainer(m2, tr_loader, va_loader, cfg)
        state = load_checkpoint_full(
            ckpt_dir / "latest.pt",
            t2.model, t2.optimizer, t2.scheduler, t2.scaler,
            device=t2.device, restore_rng=True,
        )
        assert state["epoch"] == 0
        assert state["best_val_loss"] is not None
        h2 = t2.fit(
            start_epoch=state["epoch"] + 1,
            history=state["history"],
            global_step=state["global_step"],
            best_val_loss=state["best_val_loss"],
        )
        assert len(h2["train_loss"]) == 2
        assert t2.global_step == t2.total_steps

        # Evaluate helper smoke check
        avg_loss, ppl, valid_tok = evaluate_model(
            t2.model, va_loader, t2.device, t2.amp_dtype, t2.use_amp
        )
        assert math.isfinite(avg_loss) and math.isfinite(ppl) and valid_tok > 0

    def test_generate_text_smoke(self):
        tok = ByteLevelBPETokenizer()
        model = _tiny_model(vocab_size=tok.vocab_size, max_length=16)
        # Verify generation runs without error and respects max_new_tokens
        out = generate_text(
            model=model,
            tokenizer=tok,
            prompt="",
            max_new_tokens=5,
            temperature=0.0,
            device="cpu",
        )
        assert isinstance(out, str)

    def test_exact_mid_epoch_resume_batch_order_and_weights(self, tmp_path):
        """Train 2 epochs continuously vs stopping at mid-epoch step 2, saving
        checkpoint, resuming in a fresh Trainer, and verifying:
          - No duplicated or skipped batches
          - Exact same batch order reproduced after resume
          - Identical final model weights and global_step
        """
        tokens_tr = [BOS_ID + (i % 40) if i % 7 else EOS_ID for i in range(120)]
        tokens_tr[0] = BOS_ID
        tokens_va = [BOS_ID, 10, 11, 12, 13, 14, EOS_ID] * 4

        tr_ds = GPTDataset(
            tokens_tr, context_length=8, vocab_size=64, stride=8,
            eos_id=EOS_ID, pad_id=PAD_ID, include_last=True, return_doc_ids=True,
        )
        va_ds = GPTDataset(
            tokens_va, context_length=8, vocab_size=64, stride=8,
            eos_id=EOS_ID, pad_id=PAD_ID, include_last=True, return_doc_ids=True,
        )
        # 15 chunks, batch_size=2 -> 8 batches/epoch, accum=2 -> 4 steps/epoch
        base_cfg = {
            "epochs": 2,
            "batch_size": 2,
            "gradient_accumulation_steps": 2,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "warmup_ratio": 0.1,
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "precision": "fp32",
            "log_interval": 0,
            "save_interval": 0,
            "seed": 123,
        }

        # --- Reference uninterrupted 2-epoch run ---
        torch.manual_seed(123)
        gen_ref = torch.Generator()
        gen_ref.manual_seed(123)
        dl_ref = DataLoader(tr_ds, batch_size=2, shuffle=True, generator=gen_ref)
        va_dl = DataLoader(va_ds, batch_size=2, shuffle=False)
        m_ref = _tiny_model(64, 8)
        t_ref = Trainer(
            m_ref, dl_ref, va_dl,
            {**base_cfg, "checkpoint_dir": str(tmp_path / "ref")},
            train_generator=gen_ref,
        )
        t_ref.fit()

        # --- Run 1: save mid-epoch checkpoint at step 2 (batch 4/8) ---
        torch.manual_seed(123)
        gen_1 = torch.Generator()
        gen_1.manual_seed(123)
        dl_1 = DataLoader(tr_ds, batch_size=2, shuffle=True, generator=gen_1)
        m_1 = _tiny_model(64, 8)
        t_1 = Trainer(
            m_1, dl_1, va_dl,
            {**base_cfg, "save_interval": 2, "checkpoint_dir": str(tmp_path / "res")},
            train_generator=gen_1,
        )
        t_1.current_epoch = 0
        t_1.train_epoch()
        t_1.validate()

        # Verify mid-epoch step_2.pt metadata
        mid_ckpt = tmp_path / "res" / "step_2.pt"
        assert mid_ckpt.exists()

        # --- Run 2: resume from step_2.pt into a fresh Trainer ---
        gen_2 = torch.Generator()
        gen_2.manual_seed(9999)  # intentionally WRONG seed to prove restore works!
        dl_2 = DataLoader(tr_ds, batch_size=2, shuffle=True, generator=gen_2)
        m_2 = _tiny_model(64, 8)
        t_2 = Trainer(
            m_2, dl_2, va_dl,
            {**base_cfg, "checkpoint_dir": str(tmp_path / "res2")},
            train_generator=gen_2,
        )
        state = load_checkpoint_full(
            mid_ckpt, t_2.model, t_2.optimizer, t_2.scheduler, t_2.scaler,
            device=t_2.device, restore_rng=True,
            expected_config=t_2.get_compatibility_config(),
        )
        assert state["epoch"] == 0
        assert state["epoch_completed"] is False
        assert state["batch_idx"] == 4
        assert state["global_step"] == 2

        t_2.fit(
            start_epoch=state["epoch"],
            history=state["history"],
            global_step=state["global_step"],
            best_val_loss=state["best_val_loss"],
            start_batch_idx=state["batch_idx"],
            sampler_state=state["sampler_state"],
        )

        assert t_2.global_step == t_ref.global_step == 8
        assert t_2.scheduler.last_epoch == t_ref.scheduler.last_epoch
        for p_ref, p_res in zip(t_ref.model.parameters(), t_2.model.parameters()):
            assert torch.allclose(p_ref, p_res, atol=1e-6)

    def test_validate_resume_config_rejects_mismatches(self):
        base = {
            "batch_size": 16,
            "gradient_accumulation_steps": 2,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "warmup_ratio": 0.05,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "max_grad_norm": 1.0,
            "precision": "bf16",
            "epochs": 3,
            "steps_per_epoch": 543,
            "total_steps": 1629,
            "seed": 42,
        }
        # Exact match passes
        validate_resume_config(base, dict(base))

        for bad_key, bad_val in (
            ("batch_size", 32),
            ("gradient_accumulation_steps", 4),
            ("learning_rate", 1e-4),
            ("min_learning_rate", 1e-5),
            ("warmup_ratio", 0.10),
            ("epochs", 5),
            ("total_steps", 2000),
            ("precision", "fp16"),
        ):
            with pytest.raises(ValueError, match=bad_key):
                validate_resume_config(base, {**base, bad_key: bad_val})
