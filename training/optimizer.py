
import torch
import torch.nn as nn


def create_optimizer(
    model,
    learning_rate=3e-4,
    betas=(0.9, 0.95),
    eps=1e-8,
    weight_decay=0.1
):
    """
    Create an AdamW optimizer for the GPT model.

    Args:
        model: GPT model.
        learning_rate: Initial learning rate.
        betas: AdamW momentum coefficients.
        eps: Numerical stability constant.
        weight_decay: Decoupled weight decay coefficient.

    Returns:
        torch.optim.AdamW
    """

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative.")
    if eps <= 0:
        raise ValueError("eps must be positive.")

    decay_parameters = []
    no_decay_parameters = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.ndim == 1 or name.endswith(".bias"):
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)

    parameter_groups = [
        {
            "params": decay_parameters,
            "weight_decay": weight_decay
        },
        {
            "params": no_decay_parameters,
            "weight_decay": 0.0
        }
    ]

    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=learning_rate,
        betas=betas,
        eps=eps
    )

    return optimizer
