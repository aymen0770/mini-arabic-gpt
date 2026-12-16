
from pathlib import Path
import json
import torch
from torch.utils.data import Dataset


class GPTDataset(Dataset):
    def __init__(self, token_ids, context_length=256):
        self.tokens = torch.tensor(
            token_ids,
            dtype=torch.long
        )
        self.context_length = context_length

        if len(self.tokens) <= context_length:
            raise ValueError(
                "Dataset must contain more tokens "
                "than context_length."
            )

    def __len__(self):
        return len(self.tokens) - self.context_length

    def __getitem__(self, index):
        x = self.tokens[
            index:index + self.context_length
        ]

        y = self.tokens[
            index + 1:index + self.context_length + 1
        ]

        return x, y


def load_token_ids(path):
    path = Path(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )
