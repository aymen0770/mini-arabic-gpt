
import torch
import torch.nn as nn

from model.embeddings import InputEmbedding
from model.transformer_block import TransformerBlock
from model.layer_norm import LayerNorm


class GPTModel(nn.Module):

    def __init__(
        self,
        vocab_size=8192,
        max_length=256,
        embedding_dim=320,
        num_heads=4,
        num_layers=4,
        hidden_dim=1280,
        dropout=0.1
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.max_length = max_length

        # Input embeddings
        self.token_embedding = InputEmbedding(
            vocab_size=vocab_size,
            max_length=max_length,
            embedding_dim=embedding_dim,
            dropout=dropout
        )

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # Final normalization
        self.final_norm = LayerNorm(embedding_dim)

        # Language modeling head
        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, input_ids):

        x = self.token_embedding(input_ids)

        for block in self.transformer_blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits
