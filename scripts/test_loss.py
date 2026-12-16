
import torch

from training.loss import GPTLoss


def test_gpt_loss():

    print("Testing GPT Loss Function...\n")

    batch_size = 4
    sequence_length = 32
    vocab_size = 8192

    logits = torch.randn(
        batch_size,
        sequence_length,
        vocab_size,
        requires_grad=True
    )

    targets = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length)
    )

    criterion = GPTLoss()

    loss = criterion(logits, targets)

    print(f"Loss: {loss.item():.6f}")
    print(f"Loss shape: {loss.shape}")

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    # Test backward propagation
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    print("Forward pass: Passed")
    print("Backward pass: Passed")
    print("\nAll GPT Loss tests passed!")


if __name__ == "__main__":
    test_gpt_loss()
