from pathlib import Path
import json
import torch
from torch.utils.data import Dataset


class GPTDataset(Dataset):
    """
    What I am: a dataset for training a GPT model.
    I take one long list of token IDs and give back small pieces.
    Each piece has an input (x) and a target (y).
    The target is the input moved one token to the right,
    because the model learns to guess the next token.
    """

    def __init__(self, token_ids, context_length=256):
        """
        What I do: I get the token IDs and the context length.
        I turn the IDs into a PyTorch tensor.
        """
        # I put all token IDs in one tensor of integers.
        self.tokens = torch.as_tensor(
            token_ids,
            dtype=torch.long
        ).clone().detach()

        # This is how many tokens the model sees at one time.
        self.context_length = context_length

        # I need more tokens than the context length.
        # If not, I cannot make even one (x, y) pair.
        if len(self.tokens) <= context_length:
            raise ValueError(
                "Dataset must contain more tokens "
                "than context_length."
            )

    def __len__(self):
        """
        What I do: I tell how many samples I have.
        The last window needs one extra token for y,
        so I subtract context_length.
        """
        return len(self.tokens) - self.context_length

    def __getitem__(self, index):
        """
        What I do: I return one sample (x, y) at this index.
        Example with context_length = 3 and tokens [10, 11, 12, 13, 14]:
        index 0 -> x = [10, 11, 12], y = [11, 12, 13]
        """
        # x = the input tokens.
        x = self.tokens[
            index:index + self.context_length
        ]

        # y = the same tokens moved one step to the right.
        y = self.tokens[
            index + 1:index + self.context_length + 1
        ]

        return x, y


def load_token_ids(path):
    """
    What I do: I read a JSON file that has a list of token IDs.
    I return the list. I use it to load train.json, validation.json,
    and test.json.
    """
    path = Path(path)

    # I read the file as text, then I turn the JSON into a Python list.
    return json.loads(
        path.read_text(encoding="utf-8")
    )