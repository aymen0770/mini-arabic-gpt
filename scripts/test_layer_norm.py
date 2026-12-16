
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.layer_norm import LayerNorm


def test_layer_norm():
    batch_size = 4
    sequence_length = 32
    embedding_dim = 320

    model = LayerNorm(embedding_dim=embedding_dim)

    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    output = model(x)

    # 1. Check output shape
    assert output.shape == x.shape

    # 2. Check normalization
    means = output.mean(dim=-1)
    variances = output.var(dim=-1, unbiased=False)

    assert torch.allclose(
        means,
        torch.zeros_like(means),
        atol=1e-5
    )

    assert torch.allclose(
        variances,
        torch.ones_like(variances),
        atol=1e-4
    )

    # 3. Check gradients
    loss = output.mean()
    loss.backward()

    assert model.scale.grad is not None
    assert model.shift.grad is not None

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Scale parameters:", model.scale.numel())
    print("Shift parameters:", model.shift.numel())
    print("Mean check: passed")
    print("Variance check: passed")
    print("Gradient check: passed")
    print("All LayerNorm tests passed!")


if __name__ == "__main__":
    test_layer_norm()
