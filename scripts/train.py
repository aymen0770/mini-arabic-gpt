
import argparse
import json
import random
import sys
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.gpt_model import GPTModel
from data.dataset import GPTDataset, load_token_ids
from training.trainer import Trainer
from training.checkpoint import load_checkpoint_full


def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    set_seed(seed)

    # Validate encoded dataset paths
    train_path = Path(data_config["train_path"])
    val_path = Path(data_config["validation_path"])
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

    # Create datasets (validates token IDs against model vocab_size)
    train_dataset = GPTDataset(
        train_tokens,
        context_length=model_config["max_length"],
        vocab_size=model_config["vocab_size"],
    )
    val_dataset = GPTDataset(
        val_tokens,
        context_length=model_config["max_length"],
        vocab_size=model_config["vocab_size"],
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        drop_last=False,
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
    )

    print("========== TRAINING SETUP ==========")
    print(f"Device:             {trainer.device}")
    print(f"Precision:          {trainer.precision} (AMP={trainer.use_amp})")
    print(f"Seed:               {seed}")
    print(f"Model parameters:   {total_params:,}")
    print(f"Vocab size:         {model_config['vocab_size']}")
    print(f"Train tokens:       {len(train_tokens):,} ({len(train_dataset):,} samples)")
    print(f"Validation tokens:  {len(val_tokens):,} ({len(val_dataset):,} samples)")
    print(f"Batch size:         {training_config['batch_size']}")
    print(f"Grad accumulation:  {trainer.accumulation_steps}")
    print(f"Steps per epoch:    {trainer.steps_per_epoch}")
    print(f"Total opt steps:    {trainer.total_steps}")
    print(f"Checkpoint dir:     {trainer.checkpoint_dir}")
    print("====================================\n")

    start_epoch = 0
    history = None
    global_step = 0

    if args.resume is not None:
        state = load_checkpoint_full(
            path=args.resume,
            model=trainer.model,
            optimizer=trainer.optimizer,
            scheduler=trainer.scheduler,
            scaler=trainer.scaler,
            device=trainer.device,
        )
        start_epoch = state["epoch"] + 1
        history = state["history"]
        global_step = state["global_step"]
        print(
            f"Resuming training from epoch {start_epoch + 1}/{trainer.epochs} "
            f"(global_step={global_step})"
        )

    history = trainer.fit(
        start_epoch=start_epoch,
        history=history,
        global_step=global_step,
    )

    print("\nTraining completed.")
    print("Training history:")
    print(history)


if __name__ == "__main__":
    main()
