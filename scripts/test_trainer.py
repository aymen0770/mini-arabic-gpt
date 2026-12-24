import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, TensorDataset

from model.gpt_model import GPTModel
from training.trainer import Trainer
from training.checkpoint import load_checkpoint_full


def main():
    torch.manual_seed(42)

    vocab_size = 300
    context_length = 16

    model = GPTModel(
        vocab_size=vocab_size,
        embedding_dim=320,
        num_heads=4,
        num_layers=4,
        max_length=context_length,
        hidden_dim=1280,
        dropout=0.1
    )

    train_tokens = torch.randint(0, vocab_size, (200,))
    val_tokens = torch.randint(0, vocab_size, (100,))

    from data.dataset import GPTDataset

    train_dataset = GPTDataset(train_tokens, context_length)
    val_dataset = GPTDataset(val_tokens, context_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=4
    )

    config = {
        "epochs": 2,
        "gradient_accumulation_steps": 2,
        "learning_rate": 3e-4,
        "min_learning_rate": 3e-5,
        "warmup_ratio": 0.05,
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "precision": "fp16"
    }

    trainer = Trainer(model, train_loader, val_loader, config)

    trainer.epochs = 1
    history = trainer.fit()
    restored_model = GPTModel(
    vocab_size=vocab_size,
    embedding_dim=320,
    num_heads=4,
    num_layers=4,
    max_length=context_length,
    hidden_dim=1280,
    dropout=0.1
    )

    restored_trainer = Trainer(
        restored_model,
        train_loader,
        val_loader,
        config
    )

    state = load_checkpoint_full(
        "checkpoints/epoch_1.pt",
        restored_trainer.model,
        restored_trainer.optimizer,
        restored_trainer.scheduler,
        restored_trainer.scaler,
        restored_trainer.device
    )
    loaded_epoch = state["epoch"]
    loaded_history = state["history"]

    weights_match = all(
        torch.equal(original, restored)
        for original, restored in zip(
            trainer.model.parameters(),
            restored_trainer.model.parameters()
        )
    )

    print(f"Restored epoch: {loaded_epoch}")
    print(f"Restored global_step: {state['global_step']}")
    print(f"Restored weights match: {weights_match}")
    resumed_history = restored_trainer.fit(
        start_epoch=loaded_epoch + 1,
        history=loaded_history,
        global_step=state["global_step"]
    )
    assert restored_trainer.global_step == restored_trainer.total_steps

    print("\nResumed Training History:")
    print(resumed_history)

    print("\nTraining History:")
    print(history)


if __name__ == "__main__":
    main()