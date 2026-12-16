
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from collections import Counter
from tokenizer.bpe import select_best_pair


pair_counts = Counter({
    (10, 20): 4,
    (20, 10): 2,
    (30, 40): 4,
})

best_pair = select_best_pair(pair_counts)

print("Pair frequencies:", pair_counts)
print("Selected pair:", best_pair)

# Both (10, 20) and (30, 40) have frequency 4.
# Lexicographically smaller pair should win.
assert best_pair == (10, 20)

# Empty input
assert select_best_pair(Counter()) is None

print("\nBest pair selection test passed!")
