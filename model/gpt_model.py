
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

        # GPT-2 style initialization (std=0.02 instead of PyTorch's
        # default std=1.0 for embeddings).
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, input_ids, doc_ids=None, position_ids=None):
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape [batch, sequence], got {tuple(input_ids.shape)}."
            )
        seq_len = input_ids.shape[1]
        if seq_len < 1 or seq_len > self.max_length:
            raise ValueError(
                f"Sequence length ({seq_len}) must be in [1, {self.max_length}]."
            )
        if doc_ids is not None and doc_ids.shape != input_ids.shape:
            raise ValueError(
                f"doc_ids shape {tuple(doc_ids.shape)} must match "
                f"input_ids shape {tuple(input_ids.shape)}."
            )

        x = self.token_embedding(input_ids, doc_ids=doc_ids, position_ids=position_ids)

        for block in self.transformer_blocks:
            x = block(x, doc_ids=doc_ids)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits
