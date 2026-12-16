
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.attention import SelfAttention


def test_scaled_attention():
    torch.manual_seed(42)

    attention = SelfAttention(
        embedding_dim=320,
        num_heads=4
    )

    x = torch.randn(4, 32, 320)

    Q, K, V = attention(x)

    output, weights = attention.scaled_dot_product_attention(
        Q, K, V
    )

    assert output.shape == (4, 4, 32, 80)
    assert weights.shape == (4, 4, 32, 32)

    # Every attention row must sum to 1
    row_sums = weights.sum(dim=-1)

    assert torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-6
    )

    # Future positions must have zero attention
    future_mask = attention.create_causal_mask(
        sequence_length=32,
        device=x.device
    )

    assert torch.all(weights.masked_select(
        future_mask.unsqueeze(0).unsqueeze(0)
    ) == 0)

    # Output must contain finite values
    assert torch.isfinite(output).all()

    # Gradient test
    loss = output.mean()
    loss.backward()

    assert attention.query.weight.grad is not None
    assert attention.key.weight.grad is not None
    assert attention.value.weight.grad is not None

    print("Output shape:", output.shape)
    print("Attention weights shape:", weights.shape)
    print("Softmax row sum test: passed")
    print("Causal masking test: passed")
    print("Finite output test: passed")
    print("Gradient test: passed")
    print("All Scaled Dot-Product Attention tests passed!")


if __name__ == "__main__":
    test_scaled_attention()
