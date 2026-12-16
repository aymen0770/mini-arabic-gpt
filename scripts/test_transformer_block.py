
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.transformer_block import TransformerBlock


def test_transformer_block():

    # 1. Create input tensor
    x = torch.randn(4, 32, 320)

    # 2. Create Transformer Block
    block = TransformerBlock(
        embedding_dim=320,
        num_heads=4,
        hidden_dim=1280,
        dropout=0.1
    )

    # 3. Forward pass
    output = block(x)

    # 4. Check output shape
    assert output.shape == (4, 32, 320)

    # 5. Check finite output
    assert torch.isfinite(output).all()

    # 6. Count parameters
    total_parameters = sum(
        parameter.numel()
        for parameter in block.parameters()
    )

    # 7. Backward pass
    loss = output.mean()
    loss.backward()

    # 8. Check gradients
    for name, parameter in block.named_parameters():

        assert parameter.grad is not None, (
            f"Missing gradient: {name}"
        )

        assert torch.isfinite(parameter.grad).all(), (
            f"Invalid gradient: {name}"
        )

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_parameters)
    print("Finite output test: passed")
    print("Gradient tests: passed")
    print("Transformer Block CPU test passed!")


if __name__ == "__main__":
    test_transformer_block()
