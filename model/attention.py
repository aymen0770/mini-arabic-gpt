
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

    def scaled_dot_product_attention(self, Q, K, V):
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        scores = scores / (self.head_dim ** 0.5)

        sequence_length = Q.shape[-2]

        mask = self.create_causal_mask(
            sequence_length,
            Q.device
        )

        scores = scores.masked_fill(mask, float("-inf"))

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

    def forward(self, x):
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
            Q, K, V
        )

        # 4. Combine heads and project
        output = self.combine_heads(attention_output)

        return output
