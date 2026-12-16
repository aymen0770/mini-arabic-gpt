
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import load_tokenizer, encode


artifacts_dir = PROJECT_ROOT / "tokenizer" / "artifacts"

vocab, merges, config = load_tokenizer(str(artifacts_dir))

test_texts = [
    "مرحبا بالعالم",
    "Hello world!",
    "Mini Arabic GPT 2026",
    "السلام عليكم ورحمة الله وبركاته.",
    "Python و PyTorch",
]

for text in test_texts:
    token_ids = encode(text, merges)

    print("\nText:", text)
    print("Token IDs:", token_ids)
    print("Token count:", len(token_ids))

    assert len(token_ids) > 0

    assert all(
        token_id in vocab
        for token_id in token_ids
    )

print("\nEncoding test passed!")
