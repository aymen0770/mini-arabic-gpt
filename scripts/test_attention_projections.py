
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.attention import SelfAttention


def test_attention_heads():
    x = torch.randn(4, 32, 320)

    attention = SelfAttention(
        embedding_dim=320,
        num_heads=4
    )

    Q, K, V = attention(x)

    expected_shape = (4, 4, 32, 80)

    assert Q.shape == expected_shape
    assert K.shape == expected_shape
    assert V.shape == expected_shape

    assert attention.head_dim == 80
    assert attention.num_heads == 4

    print("Q shape:", Q.shape)
    print("K shape:", K.shape)
    print("V shape:", V.shape)

    print("Number of heads:", attention.num_heads)
    print("Head dimension:", attention.head_dim)

    print("All Multi-Head splitting tests passed!")


if __name__ == "__main__":
    test_attention_heads()
