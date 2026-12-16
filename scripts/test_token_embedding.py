import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.embeddings import TokenEmbedding



def test_token_embedding():
    vocab_size = 8192
    embedding_dim = 320
    batch_size = 4
    sequence_length = 32

    model = TokenEmbedding(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim
    )

    # Simulate a batch of token IDs
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, sequence_length)
    )

    # Forward pass
    output = model(input_ids)

    # Check output shape
    assert output.shape == (
        batch_size,
        sequence_length,
        embedding_dim
    )

    # Check output type
    assert output.dtype == torch.float32

    # Test backward pass
    loss = output.mean()
    loss.backward()

    # Check that embedding gradients exist
    assert model.embedding.weight.grad is not None

    print("Input shape:", input_ids.shape)
    print("Output shape:", output.shape)
    print("Embedding parameters:", model.embedding.weight.numel())
    print("Gradient test: passed")
    print("All TokenEmbedding tests passed!")


if __name__ == "__main__":
    test_token_embedding()
