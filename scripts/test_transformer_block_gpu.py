
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.transformer_block import TransformerBlock


def test_transformer_block_gpu():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    device = torch.device("cuda")

    # 1. Create input on GPU
    x = torch.randn(
        4, 32, 320,
        device=device,
        requires_grad=True
    )

    # 2. Create Transformer Block on GPU
    block = TransformerBlock(
        embedding_dim=320,
        num_heads=4,
        hidden_dim=1280,
        dropout=0.1
    ).to(device)

    # 3. Forward pass
    output = block(x)

    # 4. Check output
    assert output.shape == (4, 32, 320)
    assert output.device.type == "cuda"
    assert torch.isfinite(output).all()

    # 5. Backward pass
    loss = output.mean()
    loss.backward()

    # 6. Check gradients
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, (
            f"Missing gradient: {name}"
        )

        assert torch.isfinite(parameter.grad).all(), (
            f"Invalid gradient: {name}"
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Input device:", x.device)
    print("Output device:", output.device)
    print("Output shape:", output.shape)
    print("GPU forward pass: passed")
    print("GPU backward pass: passed")
    print("All gradients: passed")
    print("Transformer Block GPU test passed!")


if __name__ == "__main__":
    test_transformer_block_gpu()
