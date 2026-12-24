
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.gpt_model import GPTModel
from data.dataset import GPTDataset, load_token_ids
from tokenizer.bpe import ByteLevelBPETokenizer, EOS_ID, PAD_ID
from training.trainer import Trainer
from training.checkpoint import load_checkpoint_full


def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def main():
    parser = argparse.ArgumentParser(description="Train Mini Arabic GPT.")
    parser.add_argument(
        "--model-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "model.yaml",
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "training.yaml",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=PROJECT_ROOT / "tokenizer" / "artifacts",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume training from.",
    )
    args = parser.parse_args()

    # Load configuration files
    model_config = load_config(args.model_config)["model"]
    full_train_cfg = load_config(args.training_config)
    training_config = full_train_cfg["training"]
    data_config = full_train_cfg["data"]

    # Reproducibility
    seed = int(training_config.get("seed", 42))
    deterministic = bool(training_config.get("deterministic", False))
    set_seed(seed, deterministic=deterministic)

    # Validate tokenizer matches model config
    tokenizer = ByteLevelBPETokenizer.load(str(args.tokenizer_dir))
    tokenizer.validate()
    if tokenizer.vocab_size != model_config["vocab_size"]:
        raise ValueError(
            f"Vocabulary size mismatch: tokenizer={tokenizer.vocab_size}, "
            f"configs/model.yaml={model_config['vocab_size']}."
        )

    # Validate encoded dataset paths (never mix splits)
    train_path = Path(data_config["train_path"]).resolve()
    val_path = Path(data_config["validation_path"]).resolve()
    if train_path == val_path:
        raise ValueError("train_path and validation_path must not be the same file.")
    if not train_path.exists():
        raise FileNotFoundError(
            f"Encoded training dataset not found: {train_path}\n"
            "Run data/encode_dataset.py first."
        )
    if not val_path.exists():
        raise FileNotFoundError(
            f"Encoded validation dataset not found: {val_path}\n"
            "Run data/encode_dataset.py first."
        )

    # Verify model vocab_size matches encoded dataset metadata (if present)
    meta_path = train_path.parent / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tok_vocab_size = meta.get("tokenizer_vocab_size")
        if tok_vocab_size is not None and tok_vocab_size != model_config["vocab_size"]:
            raise ValueError(
                f"Vocabulary size mismatch: configs/model.yaml has "
                f"vocab_size={model_config['vocab_size']}, but encoded dataset "
                f"metadata reports tokenizer_vocab_size={tok_vocab_size}."
            )

    # Load tokenized datasets
    train_tokens = load_token_ids(train_path)
    val_tokens = load_token_ids(val_path)

    ctx_len = model_config["max_length"]

    # Non-overlapping packed chunks with document-boundary attention masking
    # and cross-document target masking (EOS -> next BOS ignored).
    train_dataset = GPTDataset(
        train_tokens,
        context_length=ctx_len,
        vocab_size=model_config["vocab_size"],
        stride=ctx_len,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        include_last=True,
        return_doc_ids=True,
    )
    val_dataset = GPTDataset(
        val_tokens,
        context_length=ctx_len,
        vocab_size=model_config["vocab_size"],
        stride=ctx_len,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        include_last=True,
        return_doc_ids=True,
    )

    pin_memory = torch.cuda.is_available()
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        drop_last=False,
        pin_memory=pin_memory,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
    )

    # Create model
    model = GPTModel(**model_config)
    total_params = sum(p.numel() for p in model.parameters())

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        train_generator=train_generator,
    )

    eff_batch = training_config["batch_size"] * trainer.accumulation_steps
    print("========== TRAINING SETUP ==========")
    print(f"Device:             {trainer.device}")
    print(f"Precision:          {trainer.precision} (AMP={trainer.use_amp}, dtype={trainer.amp_dtype}, scaler={trainer.use_scaler})")
    print(f"Seed / determin.:   {seed} / {deterministic}")
    print(f"Model parameters:   {total_params:,}")
    print(f"Vocab size:         {model_config['vocab_size']} (matches tokenizer)")
    print(f"Context length:     {ctx_len} (stride={ctx_len}, doc boundary + rel-pos mask=ON)")
    print(f"Train tokens:       {len(train_tokens):,} ({len(train_dataset):,} chunks)")
    print(f"Validation tokens:  {len(val_tokens):,} ({len(val_dataset):,} chunks)")
    print(f"Micro-batch size:   {training_config['batch_size']}")
    print(f"Grad accumulation:  {trainer.accumulation_steps}")
    print(f"Effective batch:    {eff_batch} ({eff_batch * ctx_len:,} tokens/step)")
    print(f"Steps per epoch:    {trainer.steps_per_epoch}")
    print(f"Total opt steps:    {trainer.total_steps}")
    print(f"Checkpoint dir:     {trainer.checkpoint_dir}")
    print("====================================\n")

    start_epoch = 0
    start_batch_idx = 0
    history = None
    global_step = 0
    best_val_loss = None
    sampler_state = None

    if args.resume is not None:
        state = load_checkpoint_full(
            path=args.resume,
            model=trainer.model,
            optimizer=trainer.optimizer,
            scheduler=trainer.scheduler,
            scaler=trainer.scaler,
            device=trainer.device,
            restore_rng=True,
            expected_config=trainer.get_compatibility_config(),
        )
        if state["epoch_completed"]:
            start_epoch = state["epoch"] + 1
            start_batch_idx = 0
        else:
            start_epoch = state["epoch"]
            start_batch_idx = state["batch_idx"]
        history = state["history"]
        global_step = state["global_step"]
        best_val_loss = state["best_val_loss"]
        sampler_state = state["sampler_state"]
        print(
            f"Resuming training at epoch {start_epoch + 1}/{trainer.epochs}, "
            f"batch {start_batch_idx}/{len(train_loader)} "
            f"(global_step={global_step}, best_val_loss={best_val_loss})"
        )

    history = trainer.fit(
        start_epoch=start_epoch,
        history=history,
        global_step=global_step,
        best_val_loss=best_val_loss,
        start_batch_idx=start_batch_idx,
        sampler_state=sampler_state,
    )

    print("\nTraining completed.")
    print("Training history:")
    print(history)


if __name__ == "__main__":
    main()
