
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import GPTDataset, load_token_ids


# Load training data
train_path = PROJECT_ROOT / "data" / "processed" / "train.json"
token_ids = load_token_ids(train_path)

# Create Dataset
dataset = GPTDataset(
    token_ids=token_ids,
    context_length=32
)

# Create DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    drop_last=True
)

# Get one batch
x, y = next(iter(dataloader))

print("Input batch shape:", x.shape)
print("Target batch shape:", y.shape)

print("Input dtype:", x.dtype)
print("Target dtype:", y.dtype)

# Tests
assert x.shape == (4, 32)
assert y.shape == (4, 32)

assert x.dtype == torch.long
assert y.dtype == torch.long

assert torch.equal(x[:, 1:], y[:, :-1])

print("\nAll DataLoader tests passed!")
