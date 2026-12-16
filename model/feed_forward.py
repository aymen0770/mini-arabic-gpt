
import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(
        self,
        embedding_dim=320,
        hidden_dim=1280,
        dropout=0.1
    ):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.layers(x)
