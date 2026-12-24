
import torch
import torch.nn as nn


def compute_position_ids(doc_ids: torch.Tensor, max_length: int) -> torch.Tensor:
    """Compute 0-based document-relative position IDs resetting at every boundary.

    Args:
        doc_ids: [batch_size, sequence_length] integer tensor. Padding tokens
            must have doc_ids < 0.
        max_length: Maximum supported positional embedding index + 1.

    Returns:
        [batch_size, sequence_length] long tensor with values in [0, max_length - 1].
        Every new document starts at position 0, and padding positions get 0.
    """
    if doc_ids.ndim != 2:
        raise ValueError(
            f"doc_ids must have shape [batch, sequence], got {tuple(doc_ids.shape)}."
        )
    batch_size, seq_len = doc_ids.shape
    device = doc_ids.device

    is_new_doc = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    if seq_len > 1:
        is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]

    indices = (
        torch.arange(seq_len, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, seq_len)
    )
    start_indices = torch.where(is_new_doc, indices, torch.zeros_like(indices))
    last_start = torch.cummax(start_indices, dim=1).values
    position_ids = indices - last_start

    # Padding positions (doc_ids < 0) safely map to position 0.
    position_ids = torch.where(
        doc_ids >= 0, position_ids, torch.zeros_like(position_ids)
    )
    return position_ids.clamp(0, max_length - 1)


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

    def forward(self, input_ids, doc_ids=None, position_ids=None):
        sequence_length = input_ids.shape[1]
        max_length = self.position_embedding.embedding.num_embeddings

        token_vectors = self.token_embedding(input_ids)

        if position_ids is not None:
            if position_ids.shape != input_ids.shape:
                raise ValueError(
                    f"position_ids shape {tuple(position_ids.shape)} must match "
                    f"input_ids shape {tuple(input_ids.shape)}."
                )
            if position_ids.min() < 0 or position_ids.max() >= max_length:
                raise ValueError(
                    f"position_ids must be in [0, {max_length - 1}]."
                )
            position_vectors = self.position_embedding.embedding(position_ids.long())
        elif doc_ids is not None:
            rel_pos = compute_position_ids(doc_ids, max_length=max_length)
            position_vectors = self.position_embedding.embedding(rel_pos)
        else:
            position_vectors = self.position_embedding(
                sequence_length
            ).unsqueeze(0)

        combined = token_vectors + position_vectors

        return self.dropout(combined)
