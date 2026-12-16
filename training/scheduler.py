
import math
import torch


def create_scheduler(
    optimizer,
    total_steps,
    warmup_ratio=0.05,
    max_lr=3e-4,
    min_lr=3e-5
):
    """
    Create a Linear Warmup + Cosine Decay learning rate scheduler.

    Args:
        optimizer: PyTorch optimizer.
        total_steps: Total number of optimizer update steps.
        warmup_ratio: Fraction of steps used for warmup.
        max_lr: Maximum learning rate.
        min_lr: Minimum learning rate.

    Returns:
        torch.optim.lr_scheduler.LambdaLR
    """

    if total_steps < 2:
        raise ValueError("total_steps must be at least 2.")

    if not 0 < warmup_ratio < 1:
        raise ValueError("warmup_ratio must be between 0 and 1.")

    if not 0 < min_lr <= max_lr:
        raise ValueError("min_lr must be positive and <= max_lr.")

    # Ensure optimizer starts with the expected maximum LR.
    for group in optimizer.param_groups:
        if not math.isclose(group["lr"], max_lr, rel_tol=1e-9):
            raise ValueError(
                "Optimizer learning rate must equal max_lr."
            )

    warmup_steps = max(1, int(total_steps * warmup_ratio))

    if warmup_steps >= total_steps:
        raise ValueError("Warmup steps must be less than total steps.")

    min_lr_ratio = min_lr / max_lr
    decay_steps = total_steps - warmup_steps

    def lr_lambda(current_step):

        # Phase 1: Linear Warmup
        if current_step < warmup_steps:
            return (current_step + 1) / warmup_steps

        # Phase 2: Cosine Decay
        if decay_steps <= 1:
            return min_lr_ratio

        progress = (
            (current_step - warmup_steps) / (decay_steps - 1)
        )

        progress = min(max(progress, 0.0), 1.0)

        cosine_factor = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return (
            min_lr_ratio
            + (1.0 - min_lr_ratio) * cosine_factor
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda
    )

    return scheduler
