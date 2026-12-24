
import torch
import torch.nn as nn

from model.attention import SelfAttention
from model.layer_norm import LayerNorm
from model.feed_forward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim=320,
        num_heads=4,
        hidden_dim=1280,
        dropout=0.1
    ):
        super().__init__()

        # First Layer Normalization
        self.ln1 = LayerNorm(embedding_dim)

        # Causal Multi-Head Self-Attention
        self.attention = SelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads
        )

        # Second Layer Normalization
        self.ln2 = LayerNorm(embedding_dim)

        # Feed-Forward Network
        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

    def forward(self, x, doc_ids=None):

        # Stage 1: Pre-LN Self-Attention + Residual
        attention_output = self.attention(
            self.ln1(x),
            doc_ids=doc_ids
        )

        x = x + attention_output

        # Stage 2: Pre-LN Feed-Forward + Residual
        ffn_output = self.feed_forward(
            self.ln2(x)
        )

        x = x + ffn_output

        return x
