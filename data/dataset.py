from pathlib import Path
import json
import torch
from torch.utils.data import Dataset


class GPTDataset(Dataset):
    """
    Dataset for causal language model training.

    Supports both:
    - Legacy sliding-window mode (stride=1, return_doc_ids=False) returning (x, y).
    - Packed non-overlapping chunk mode (stride=context_length, eos_id=EOS_ID,
      include_last=True, return_doc_ids=True) returning (x, y, doc_ids), where:
        * Cross-document attention is blocked via doc_ids.
        * Cross-document next-token targets (EOS -> next BOS) are masked with ignore_index (-100).
        * Final incomplete chunks are padded with pad_id (targets=-100, doc_id=-1).
    """

    def __init__(
        self,
        token_ids,
        context_length=256,
        vocab_size=None,
        stride=None,
        eos_id=None,
        pad_id=0,
        ignore_index=-100,
        include_last=False,
        return_doc_ids=False,
    ):
        if context_length < 1:
            raise ValueError("context_length must be at least 1.")

        if isinstance(token_ids, torch.Tensor):
            self.tokens = token_ids.to(dtype=torch.long).clone().detach()
        else:
            self.tokens = torch.tensor(token_ids, dtype=torch.long)

        if self.tokens.ndim != 1:
            raise ValueError("token_ids must be a 1D sequence of integers.")

        self.context_length = int(context_length)
        self.stride = 1 if stride is None else int(stride)
        if self.stride < 1:
            raise ValueError("stride must be at least 1.")

        self.eos_id = eos_id
        self.pad_id = int(pad_id)
        self.ignore_index = int(ignore_index)
        self.include_last = bool(include_last)
        self.return_doc_ids = bool(return_doc_ids)

        if len(self.tokens) < 2:
            raise ValueError("Dataset must contain at least 2 tokens.")
        if not self.include_last and len(self.tokens) <= self.context_length:
            raise ValueError(
                "Dataset must contain more tokens than context_length."
            )

        if vocab_size is not None:
            min_id = int(self.tokens.min().item())
            max_id = int(self.tokens.max().item())
            if min_id < 0 or max_id >= vocab_size:
                raise ValueError(
                    f"Token IDs must be in [0, {vocab_size - 1}], "
                    f"got [{min_id}, {max_id}]."
                )

        # Build compact per-token document IDs in O(N) using cumulative EOS count.
        # Tokens belonging to doc 0 get id 0 (including its trailing EOS).
        # The token immediately after EOS starts doc 1, etc.
        if self.eos_id is not None:
            is_eos = (self.tokens == int(self.eos_id)).to(dtype=torch.int32)
            doc_ids = torch.zeros(len(self.tokens), dtype=torch.int32)
            if len(self.tokens) > 1:
                doc_ids[1:] = torch.cumsum(is_eos[:-1], dim=0)
            self.doc_ids = doc_ids
        else:
            self.doc_ids = None

        # Precompute chunk start offsets (O(N/stride) ints; minimal RAM).
        max_full_start = len(self.tokens) - self.context_length - 1
        if max_full_start >= 0:
            self._starts = list(range(0, max_full_start + 1, self.stride))
            if self.include_last:
                last_end = self._starts[-1] + self.context_length
                if last_end < len(self.tokens) - 1:
                    self._starts.append(self._starts[-1] + self.stride)
        else:
            # Dataset shorter than context_length + 1 (only reachable when include_last=True).
            self._starts = [0]

    def __len__(self):
        return len(self._starts)

    def __getitem__(self, index):
        start = self._starts[index]
        ctx = self.context_length
        total_len = len(self.tokens)

        x_end = min(start + ctx, total_len - 1)
        valid_len = x_end - start

        if valid_len == ctx:
            x = self.tokens[start:start + ctx]
            y = self.tokens[start + 1:start + ctx + 1]
            if self.doc_ids is not None:
                d_x = self.doc_ids[start:start + ctx]
                d_y = self.doc_ids[start + 1:start + ctx + 1]
                # Mask cross-document prediction targets (e.g., EOS -> next BOS).
                if (d_x != d_y).any():
                    y = y.clone()
                    y[d_x != d_y] = self.ignore_index
            else:
                d_x = None
        else:
            # Final incomplete chunk: pad inputs with pad_id, targets with ignore_index,
            # and assign padding doc_id = -1 so real tokens never attend to padding.
            x = torch.full((ctx,), self.pad_id, dtype=torch.long)
            y = torch.full((ctx,), self.ignore_index, dtype=torch.long)
            x[:valid_len] = self.tokens[start:start + valid_len]
            y[:valid_len] = self.tokens[start + 1:start + valid_len + 1]

            if self.doc_ids is not None:
                d_x = torch.full((ctx,), -1, dtype=torch.int32)
                d_x[:valid_len] = self.doc_ids[start:start + valid_len]
                d_y = self.doc_ids[start + 1:start + valid_len + 1]
                cross = d_x[:valid_len] != d_y
                if cross.any():
                    y[:valid_len][cross] = self.ignore_index
            else:
                d_x = torch.full((ctx,), -1, dtype=torch.int32)
                d_x[:valid_len] = 0

        if self.return_doc_ids:
            if d_x is None:
                d_x = torch.zeros((ctx,), dtype=torch.int32)
            return x, y, d_x

        return x, y


def load_token_ids(path):
    """Read a JSON file containing a flat list of integer token IDs."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Encoded dataset not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(
        isinstance(x, int) and not isinstance(x, bool) for x in data
    ):
        raise ValueError(
            f"Encoded dataset must be a JSON list of integers: {path}"
        )
    return data