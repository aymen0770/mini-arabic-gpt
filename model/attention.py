
import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim=320, num_heads=4):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Q, K, V projections
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        # Output projection
        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def split_heads(self, x):
        batch_size, sequence_length, _ = x.shape

        x = x.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1, 2)

    def create_causal_mask(self, sequence_length, device):
        return torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=device,
                dtype=torch.bool
            ),
            diagonal=1
        )

    def scaled_dot_product_attention(self, Q, K, V, doc_ids=None):
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        scores = scores / (self.head_dim ** 0.5)

        sequence_length = Q.shape[-2]

        causal_mask = self.create_causal_mask(
            sequence_length,
            Q.device
        )

        if doc_ids is not None:
            # Allow real position i to attend to j iff:
            #   1) j <= i (causal),
            #   2) doc_ids[b, i] == doc_ids[b, j] (same document), AND
            #   3) doc_ids[b, j] >= 0 (key is not padding).
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
            key_is_valid = (doc_ids >= 0).unsqueeze(1)
            allowed = (~causal_mask.unsqueeze(0)) & same_doc & key_is_valid

            # Padded query positions (doc_ids < 0) would otherwise have all -inf rows,
            # producing NaN in softmax. Allow them to attend strictly to themselves
            # on the diagonal so outputs stay finite (loss ignores them via -100).
            query_is_pad = (doc_ids < 0).unsqueeze(2)
            diag = torch.eye(
                sequence_length, device=Q.device, dtype=torch.bool
            ).unsqueeze(0)
            allowed = allowed | (query_is_pad & diag)

            scores = scores.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        else:
            scores = scores.masked_fill(causal_mask, float("-inf"))

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        output = torch.matmul(attention_weights, V)

        return output, attention_weights

    def combine_heads(self, x):
        batch_size, num_heads, sequence_length, head_dim = x.shape

        x = x.transpose(1, 2).contiguous()

        x = x.reshape(
            batch_size,
            sequence_length,
            self.embedding_dim
        )

        return self.output_projection(x)

    def forward(self, x, doc_ids=None):
        # 1. Generate Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # 2. Split into multiple heads
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # 3. Calculate attention
        attention_output, _ = self.scaled_dot_product_attention(
            Q, K, V, doc_ids=doc_ids
        )

        # 4. Combine heads and project
        output = self.combine_heads(attention_output)

        return output
