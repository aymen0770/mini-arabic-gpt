
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import count_pairs


sequences = [
    [10, 20, 10, 20],
    [10, 20, 10],
    [10, 20],
]

pair_counts = count_pairs(sequences)

print("Pair frequencies:")

for pair, frequency in sorted(pair_counts.items()):
    print(f"{pair}: {frequency}")

# Expected frequencies
assert pair_counts[(10, 20)] == 4
assert pair_counts[(20, 10)] == 2

print("\nPair counting test passed!")
