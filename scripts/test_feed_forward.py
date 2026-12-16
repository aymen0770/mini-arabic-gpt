
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.feed_forward import FeedForward


def test_feed_forward():

    # 1. Create input tensor
    x = torch.randn(4, 32, 320)

    # 2. Create FFN
    ffn = FeedForward(
        embedding_dim=320,
        hidden_dim=1280,
        dropout=0.1
    )

    # 3. Forward pass
    output = ffn(x)

    # 4. Check output shape
    assert output.shape == (4, 32, 320)

    # 5. Check finite values
    assert torch.isfinite(output).all()

    # 6. Count parameters
    total_parameters = sum(
        parameter.numel()
        for parameter in ffn.parameters()
    )

    assert total_parameters == 820800

    # 7. Test backward pass
    loss = output.mean()
    loss.backward()

    for name, parameter in ffn.named_parameters():
        assert parameter.grad is not None, (
            f"Missing gradient: {name}"
        )

        assert torch.isfinite(parameter.grad).all()

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_parameters)
    print("Finite output test: passed")
    print("Gradient tests: passed")
    print("Feed-Forward Network test passed!")


if __name__ == "__main__":
    test_feed_forward()
