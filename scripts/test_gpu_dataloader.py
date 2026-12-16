
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import GPTDataset, load_token_ids


# Check GPU availability
device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

print("Selected device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# Load data
train_path = PROJECT_ROOT / "data" / "processed" / "train.json"
token_ids = load_token_ids(train_path)

dataset = GPTDataset(
    token_ids=token_ids,
    context_length=32
)

dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    drop_last=True
)

# Get batch
x, y = next(iter(dataloader))

# Move batch to GPU
x = x.to(device)
y = y.to(device)

print("\nInput device:", x.device)
print("Target device:", y.device)

print("Input shape:", x.shape)
print("Target shape:", y.shape)

assert x.device == device
assert y.device == device

assert x.shape == (4, 32)
assert y.shape == (4, 32)

# Simple GPU operation
result = x.float() @ y.float().T

print("\nMatrix multiplication shape:", result.shape)

if device.type == "cuda":
    torch.cuda.synchronize()

print("\nAll GPU DataLoader tests passed!")
