import os
from pathlib import Path
import torch


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    history,
    global_step=0,
    metadata=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "history": history,
    }
    if metadata is not None:
        checkpoint["metadata"] = metadata

    # Write atomically so an interrupted save cannot corrupt an existing checkpoint.
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    print(f"Checkpoint saved: {path}")


def load_checkpoint_full(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    device,
):
    """Load checkpoint and return full state dict metadata (including global_step)."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    epoch = checkpoint["epoch"]
    global_step = checkpoint.get("global_step", 0)
    history = checkpoint.get("history", {"train_loss": [], "val_loss": []})

    print(
        f"Checkpoint loaded. "
        f"Completed epoch {epoch + 1} (global_step={global_step})"
    )

    return {
        "epoch": epoch,
        "global_step": global_step,
        "history": history,
        "metadata": checkpoint.get("metadata"),
    }


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    device,
):
    state = load_checkpoint_full(
        path=path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=device,
    )
    return state["epoch"], state["history"]