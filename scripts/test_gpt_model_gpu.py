
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model.gpt_model import GPTModel


def main():

    print("Testing GPT Model on GPU...")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    model = GPTModel(
        vocab_size=8192,
        max_length=256,
        embedding_dim=320,
        num_heads=4,
        num_layers=4,
        hidden_dim=1280,
        dropout=0.1
    ).to(device)

    input_ids = torch.randint(
        0,
        8192,
        (4, 32),
        device=device
    )

    model.train()

    logits = model(input_ids)

    targets = torch.randint(
        0,
        8192,
        (4, 32),
        device=device
    )

    loss_fn = torch.nn.CrossEntropyLoss()

    loss = loss_fn(
        logits.reshape(-1, 8192),
        targets.reshape(-1)
    )

    loss.backward()

    # Verify gradients
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, (
                f"Missing gradient: {name}"
            )

            assert torch.isfinite(parameter.grad).all(), (
                f"Non-finite gradient: {name}"
            )

    print("\nGPU Test Results")
    print("----------------")

    print("Device:", logits.device)
    print("Input shape:", input_ids.shape)
    print("Output shape:", logits.shape)
    print("Loss:", loss.item())

    print("Forward pass: Passed")
    print("Backward pass: Passed")
    print("Gradient checks: Passed")

    print("\nGPT GPU test passed successfully!")


if __name__ == "__main__":
    main()
