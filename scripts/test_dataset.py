
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import GPTDataset, load_token_ids


# Load training tokens
train_path = PROJECT_ROOT / "data" / "processed" / "train.json"
token_ids = load_token_ids(train_path)

# Use a small context length for our tiny test dataset
dataset = GPTDataset(
    token_ids=token_ids,
    context_length=32
)

print("Dataset size:", len(dataset))

# Get first sample
x, y = dataset[0]

print("\nInput shape:", x.shape)
print("Target shape:", y.shape)

print("\nInput tokens:", x.tolist())
print("Target tokens:", y.tolist())

# Verify tensor types
assert isinstance(x, torch.Tensor)
assert isinstance(y, torch.Tensor)

assert x.dtype == torch.long
assert y.dtype == torch.long

# Verify shapes
assert x.shape == (32,)
assert y.shape == (32,)

# Verify next-token alignment
assert torch.equal(x[1:], y[:-1])

# Verify that target is shifted by one token
assert y[0].item() == token_ids[1]

print("\nAll GPTDataset tests passed!")
