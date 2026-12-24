
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size=8192, embedding_dim=320):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

    def forward(self, input_ids):
        return self.embedding(input_ids)




class PositionalEmbedding(nn.Module):
    def __init__(self, max_length=256, embedding_dim=320):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=max_length,
            embedding_dim=embedding_dim
        )

    def forward(self, sequence_length):
        if sequence_length < 1 or sequence_length > self.embedding.num_embeddings:
            raise ValueError(
                f"sequence_length ({sequence_length}) must be in "
                f"[1, {self.embedding.num_embeddings}]."
            )

        positions = torch.arange(
            sequence_length,
            device=self.embedding.weight.device
        )

        return self.embedding(positions)




class InputEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size=8192,
        max_length=256,
        embedding_dim=320,
        dropout=0.1
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim
        )

        self.position_embedding = PositionalEmbedding(
            max_length=max_length,
            embedding_dim=embedding_dim
        )

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, input_ids):
        sequence_length = input_ids.shape[1]

        token_vectors = self.token_embedding(input_ids)

        position_vectors = self.position_embedding(
            sequence_length
        )

        combined = token_vectors + position_vectors.unsqueeze(0)

        return self.dropout(combined)
