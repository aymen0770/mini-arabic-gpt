
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model.gpt_model import GPTModel
from training.optimizer import create_optimizer


def main():

    print("Testing AdamW Optimizer...")

    model = GPTModel(
        vocab_size=8192,
        max_length=256,
        embedding_dim=320,
        num_heads=4,
        num_layers=4,
        hidden_dim=1280,
        dropout=0.1
    )

    optimizer = create_optimizer(model)

    # Verify optimizer type
    assert isinstance(optimizer, torch.optim.AdamW)

    # Verify hyperparameters
    for group in optimizer.param_groups:
        assert group["lr"] == 3e-4
        assert group["betas"] == (0.9, 0.95)
        assert group["eps"] == 1e-8

    # Verify weight decay groups
    decay_group, no_decay_group = optimizer.param_groups

    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    # Verify all trainable parameters are included exactly once
    model_parameters = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    optimizer_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    optimizer_parameter_ids = [
        id(parameter)
        for parameter in optimizer_parameters
    ]

    assert len(optimizer_parameter_ids) == len(set(optimizer_parameter_ids))
    assert set(optimizer_parameter_ids) == model_parameters

    # Verify the number of parameters in each group
    decay_count = sum(
        parameter.numel()
        for parameter in decay_group["params"]
    )

    no_decay_count = sum(
        parameter.numel()
        for parameter in no_decay_group["params"]
    )

    print("\nAdamW Test Results")
    print("------------------")

    print("Optimizer:", type(optimizer).__name__)
    print("Learning rate:", optimizer.param_groups[0]["lr"])
    print("Betas:", optimizer.param_groups[0]["betas"])
    print("Epsilon:", optimizer.param_groups[0]["eps"])

    print("Decay parameters:", decay_count)
    print("No-decay parameters:", no_decay_count)

    print("All trainable parameters included: Passed")
    print("No duplicated parameters: Passed")
    print("Hyperparameter checks: Passed")

    print("\nAdamW optimizer test passed successfully!")


if __name__ == "__main__":
    main()
