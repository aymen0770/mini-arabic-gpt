
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.attention import SelfAttention


def test_attention_output():
    torch.manual_seed(42)

    attention = SelfAttention(
        embedding_dim=320,
        num_heads=4
    )

    x = torch.randn(4, 32, 320)

    Q, K, V = attention(x)

    head_output, weights = attention.scaled_dot_product_attention(
        Q, K, V
    )

    output = attention.combine_heads(head_output)

    assert head_output.shape == (4, 4, 32, 80)
    assert output.shape == (4, 32, 320)

    assert torch.isfinite(output).all()

    loss = output.mean()
    loss.backward()

    assert attention.output_projection.weight.grad is not None

    print("Head output shape:", head_output.shape)
    print("Final output shape:", output.shape)

    print(
        "Output projection parameters:",
        sum(p.numel() for p in attention.output_projection.parameters())
    )

    print("Gradient test: passed")
    print("Final output test: passed")
    print("All Attention Output tests passed!")


if __name__ == "__main__":
    test_attention_output()
