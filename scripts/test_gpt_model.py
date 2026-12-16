
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model.gpt_model import GPTModel


def main():

    print("Testing GPT Model...")

    # Model configuration
    vocab_size = 8192
    batch_size = 4
    sequence_length = 32

    model = GPTModel(
        vocab_size=vocab_size,
        max_length=256,
        embedding_dim=320,
        num_heads=4,
        num_layers=4,
        hidden_dim=1280,
        dropout=0.1
    )

    # Dummy input token IDs
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, sequence_length)
    )

    # Forward pass
    model.eval()

    with torch.no_grad():
        logits = model(input_ids)

    # Check output shape
    expected_shape = (
        batch_size,
        sequence_length,
        vocab_size
    )

    assert logits.shape == expected_shape

    # Check finite values
    assert torch.isfinite(logits).all()

    # Count parameters
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nGPT Model Test Results")
    print("----------------------")

    print("Input shape:", input_ids.shape)
    print("Output shape:", logits.shape)

    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    print("Output contains only finite values: True")

    print("\nGPT Model test passed successfully!")


if __name__ == "__main__":
    main()
