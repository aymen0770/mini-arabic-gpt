
import torch
import torch.nn as nn


class GPTLoss(nn.Module):
    def __init__(self, ignore_index: int = -100):
        super().__init__()

        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits, targets):
        """
        Args:
            logits: [batch_size, sequence_length, vocab_size]
            targets: [batch_size, sequence_length]

        Returns:
            Scalar cross-entropy loss.
        """

        batch_size, sequence_length, vocab_size = logits.shape

        # Flatten logits and targets
        logits = logits.reshape(
            batch_size * sequence_length,
            vocab_size
        )

        targets = targets.reshape(
            batch_size * sequence_length
        )

        loss = self.criterion(logits, targets)

        return loss
