
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.embeddings import PositionalEmbedding


def test_positional_embedding():
    max_length = 256
    embedding_dim = 320
    sequence_length = 32

    model = PositionalEmbedding(
        max_length=max_length,
        embedding_dim=embedding_dim
    )

    output = model(sequence_length)

    assert output.shape == (sequence_length, embedding_dim)
    assert output.dtype == torch.float32

    loss = output.mean()
    loss.backward()

    assert model.embedding.weight.grad is not None

    print("Output shape:", output.shape)
    print("Embedding parameters:", model.embedding.weight.numel())
    print("Gradient test: passed")
    print("All PositionalEmbedding tests passed!")


if __name__ == "__main__":
    test_positional_embedding()
