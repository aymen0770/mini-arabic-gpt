
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.embeddings import InputEmbedding


def test_input_embedding():
    vocab_size = 8192
    max_length = 256
    embedding_dim = 320

    batch_size = 4
    sequence_length = 32

    model = InputEmbedding(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=embedding_dim,
        dropout=0.1
    )

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, sequence_length)
    )

    output = model(input_ids)

    assert output.shape == (
        batch_size,
        sequence_length,
        embedding_dim
    )

    loss = output.mean()
    loss.backward()

    assert model.token_embedding.embedding.weight.grad is not None
    assert model.position_embedding.embedding.weight.grad is not None

    print("Input shape:", input_ids.shape)
    print("Output shape:", output.shape)
    print(
        "Token parameters:",
        model.token_embedding.embedding.weight.numel()
    )
    print(
        "Position parameters:",
        model.position_embedding.embedding.weight.numel()
    )
    print("Both gradient tests: passed")
    print("All InputEmbedding tests passed!")


if __name__ == "__main__":
    test_input_embedding()
