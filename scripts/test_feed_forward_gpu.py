

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.feed_forward import FeedForward


def test_feed_forward_gpu():

    # 1. Check GPU availability
    assert torch.cuda.is_available(), "CUDA is not available!"

    device = torch.device("cuda")

    # 2. Create input on GPU
    x = torch.randn(4, 32, 320, device=device)

    # 3. Create FFN on GPU
    ffn = FeedForward(
        embedding_dim=320,
        hidden_dim=1280,
        dropout=0.1
    ).to(device)

    # 4. Forward pass
    output = ffn(x)

    # 5. Verify device and shape
    assert output.device.type == "cuda"
    assert output.shape == (4, 32, 320)
    assert torch.isfinite(output).all()

    # 6. Backward pass
    loss = output.mean()
    loss.backward()

    # 7. Verify gradients
    for name, parameter in ffn.named_parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Input device:", x.device)
    print("Output device:", output.device)
    print("Output shape:", output.shape)
    print("GPU forward pass: passed")
    print("GPU backward pass: passed")
    print("FeedForward GPU test passed!")


if __name__ == "__main__":
    test_feed_forward_gpu()
