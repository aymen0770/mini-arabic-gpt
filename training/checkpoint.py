import os
import random
from pathlib import Path

import numpy as np
import torch


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        cpu_state = state["torch_cpu"]
        if not isinstance(cpu_state, torch.Tensor):
            cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state.cpu())
    if (
        "torch_cuda" in state
        and state["torch_cuda"] is not None
        and torch.cuda.is_available()
    ):
        cuda_states = [
            s.cpu() if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8)
            for s in state["torch_cuda"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def validate_resume_config(saved_config: dict | None, current_config: dict) -> None:
    """Validate that a checkpoint's training/scheduler config is compatible
    with the current run before resuming. Raises ValueError on any mismatch.
    """
    if not saved_config:
        return

    critical_keys = (
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "min_learning_rate",
        "warmup_ratio",
        "weight_decay",
        "betas",
        "eps",
        "max_grad_norm",
        "precision",
        "epochs",
        "steps_per_epoch",
        "total_steps",
        "seed",
    )

    mismatches = []
    for key in critical_keys:
        if key not in saved_config or key not in current_config:
            continue
        old_val = saved_config[key]
        new_val = current_config[key]
        # Normalize tuple/list for betas and float comparisons
        if isinstance(old_val, (list, tuple)) and isinstance(new_val, (list, tuple)):
            if list(old_val) != list(new_val):
                mismatches.append(f"  - {key}: saved={old_val} vs current={new_val}")
        elif isinstance(old_val, float) or isinstance(new_val, float):
            if abs(float(old_val) - float(new_val)) > 1e-12:
                mismatches.append(f"  - {key}: saved={old_val} vs current={new_val}")
        elif old_val != new_val:
            mismatches.append(f"  - {key}: saved={old_val} vs current={new_val}")

    if mismatches:
        details = "\n".join(mismatches)
        raise ValueError(
            "Incompatible checkpoint configuration; refusing unsafe resume:\n"
            f"{details}"
        )


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    history,
    global_step=0,
    best_val_loss=None,
    config=None,
    metadata=None,
    include_rng_state=True,
    batch_idx=0,
    epoch_completed=True,
    sampler_state=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "batch_idx": int(batch_idx),
        "epoch_completed": bool(epoch_completed),
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "history": history,
    }
    if config is not None:
        checkpoint["config"] = config
    if metadata is not None:
        checkpoint["metadata"] = metadata
    if sampler_state is not None:
        checkpoint["sampler_state"] = sampler_state
    if include_rng_state:
        checkpoint["rng_state"] = capture_rng_state()

    # Write atomically so an interrupted save cannot corrupt an existing checkpoint.
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    print(f"Checkpoint saved: {path}")


def _load_raw_checkpoint(path: Path, device):
    """Load a trusted local checkpoint (supports RNG state dicts)."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        # Checkpoints that include Python/NumPy RNG states require weights_only=False.
        return torch.load(path, map_location=device, weights_only=False)


def load_checkpoint_full(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    device="cpu",
    restore_rng=False,
    expected_config=None,
):
    """Load checkpoint, optionally validate config compatibility, and return full state."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = _load_raw_checkpoint(path, device)

    if expected_config is not None:
        validate_resume_config(checkpoint.get("config"), expected_config)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    if restore_rng and checkpoint.get("rng_state") is not None:
        restore_rng_state(checkpoint["rng_state"])

    epoch = checkpoint["epoch"]
    batch_idx = int(checkpoint.get("batch_idx", 0))
    epoch_completed = bool(checkpoint.get("epoch_completed", True))
    global_step = checkpoint.get("global_step", 0)
    best_val_loss = checkpoint.get("best_val_loss")
    history = checkpoint.get("history", {"train_loss": [], "val_loss": []})
    sampler_state = checkpoint.get("sampler_state")

    status = "completed" if epoch_completed else f"mid-epoch (batch {batch_idx})"
    print(
        f"Checkpoint loaded: epoch {epoch + 1} {status} "
        f"(global_step={global_step})"
    )

    return {
        "epoch": epoch,
        "batch_idx": batch_idx,
        "epoch_completed": epoch_completed,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "history": history,
        "config": checkpoint.get("config"),
        "metadata": checkpoint.get("metadata"),
        "sampler_state": sampler_state,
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