import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import text_to_bytes, bytes_to_ids



text = "مرحبا GPT"

byte_data = text_to_bytes(text)
token_ids = bytes_to_ids(byte_data)

print("Original text:", text)
print("UTF-8 bytes:", list(byte_data))
print("Token IDs:", token_ids)

assert len(byte_data) == len(token_ids)
assert all(4 <= token_id <= 259 for token_id in token_ids)

print("\nByte encoding test passed!")
