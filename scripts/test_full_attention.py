
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.attention import SelfAttention


def test_full_attention():
    torch.manual_seed(42)

    batch_size = 4
    sequence_length = 32
    embedding_dim = 320

    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    attention = SelfAttention(
        embedding_dim=embedding_dim,
        num_heads=4
    )

    output = attention(x)

    # Output shape
    assert output.shape == (4, 32, 320)

    # Finite values
    assert torch.isfinite(output).all()

    # Gradient test
    loss = output.mean()
    loss.backward()

    for name, parameter in attention.named_parameters():
        assert parameter.grad is not None, (
            f"Missing gradient: {name}"
        )
        assert torch.isfinite(parameter.grad).all()

    # Parameter count
    total_parameters = sum(
        p.numel() for p in attention.parameters()
    )

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_parameters)
    print("Finite output test: passed")
    print("All gradient tests: passed")
    print("Full Self-Attention test passed!")


if __name__ == "__main__":
    test_full_attention()
