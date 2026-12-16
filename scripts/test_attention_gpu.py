
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.attention import SelfAttention


def test_attention_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    device = torch.device("cuda:0")

    print("GPU:", torch.cuda.get_device_name(device))

    # Create input directly on GPU
    x = torch.randn(
        4, 32, 320,
        device=device
    )

    # Create model on GPU
    attention = SelfAttention(
        embedding_dim=320,
        num_heads=4
    ).to(device)

    # Forward pass
    output = attention(x)

    assert output.shape == (4, 32, 320)
    assert output.device == device
    assert torch.isfinite(output).all()

    # Backward pass
    loss = output.mean()
    loss.backward()

    # Check gradients
    for name, parameter in attention.named_parameters():
        assert parameter.grad is not None, (
            f"Missing gradient: {name}"
        )
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.device == device

    torch.cuda.synchronize()

    print("Input device:", x.device)
    print("Output device:", output.device)
    print("Output shape:", output.shape)
    print("Model parameters device:", next(attention.parameters()).device)
    print("GPU forward pass: passed")
    print("GPU backward pass: passed")
    print("All GPU Self-Attention tests passed!")


if __name__ == "__main__":
    test_attention_gpu()
