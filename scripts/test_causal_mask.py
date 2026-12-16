
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.attention import SelfAttention


def test_causal_mask():
    attention = SelfAttention(
        embedding_dim=320,
        num_heads=4
    )

    mask = attention.create_causal_mask(
        sequence_length=4,
        device=torch.device("cpu")
    )

    expected = torch.tensor([
        [False, True,  True,  True],
        [False, False, True,  True],
        [False, False, False, True],
        [False, False, False, False]
    ])

    assert torch.equal(mask, expected)

    print("Causal mask:")
    print(mask.int())

    print("Causal mask shape:", mask.shape)
    print("Causal mask dtype:", mask.dtype)
    print("Causal mask test passed!")


if __name__ == "__main__":
    test_causal_mask()
