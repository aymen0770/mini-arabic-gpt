
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import merge_pair


# Basic merge
sequence = [10, 20, 10, 20, 30]
pair = (10, 20)
new_token_id = 260

result = merge_pair(sequence, pair, new_token_id)

print("Original:", sequence)
print("Merged:  ", result)

assert result == [260, 260, 30]


# Overlapping pair test
sequence = [10, 10, 10]
pair = (10, 10)

result = merge_pair(sequence, pair, 260)

print("\nOverlapping test:", result)

assert result == [260, 10]


# No matching pair
sequence = [1, 2, 3]
result = merge_pair(sequence, (8, 9), 260)

assert result == [1, 2, 3]

print("\nMerge operation test passed!")
