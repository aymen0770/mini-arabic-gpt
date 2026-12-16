
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import (
    load_tokenizer,
    encode,
    decode,
)


artifacts_dir = PROJECT_ROOT / "tokenizer" / "artifacts"

vocab, merges, config = load_tokenizer(str(artifacts_dir))

test_texts = [
    "مرحبا بالعالم",
    "Hello world!",
    "Mini Arabic GPT 2026",
    "السلام عليكم ورحمة الله وبركاته.",
    "Python و PyTorch",
    "الذكاء الاصطناعي والتعلم العميق.",
    "1234567890",
    "Special characters: !@#$%^&*()",
    "مرحبا بالعالم",
    "السَّلَامُ عَلَيْكُمْ",
    "العَرَبِيَّةُ",
    "Hello   world",
    "Line 1\nLine 2\nLine 3",
    "Tabs\tbetween\twords",
    "😀 🚀 ❤️",
    "é è ñ ü",
    "مرحبا، كيف حالك؟! 123",
    "Special: <>[]{}|\\/~`",
    "",
]

for original_text in test_texts:
    token_ids = encode(original_text, merges)
    decoded_text = decode(token_ids, vocab)

    print("\nOriginal:", repr(original_text))
    print("Decoded: ", repr(decoded_text))

    assert decoded_text == original_text, (
        f"Round-trip failed for: {original_text!r}"
    )

print("\nAll round-trip tests passed!")
