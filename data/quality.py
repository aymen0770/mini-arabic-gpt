
import re
from collections import Counter

from data.encoding import detect_mojibake


ARABIC_PATTERN = re.compile(r"[\u0600-\u06FF]")
WORD_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def analyze_text_quality(text):
    """
    Calculate general quality metrics for an Arabic text.
    This function does not accept or reject documents.
    """

    if not isinstance(text, str):
        text = ""

    total_chars = len(text)
    words = WORD_PATTERN.findall(text)
    total_words = len(words)

    arabic_chars = len(ARABIC_PATTERN.findall(text))

    arabic_ratio = (
        arabic_chars / total_chars
        if total_chars > 0
        else 0.0
    )

    url_count = len(URL_PATTERN.findall(text))

    word_counts = Counter(words)

    repeated_word_ratio = (
        sum(count - 1 for count in word_counts.values() if count > 1)
        / total_words
        if total_words > 0
        else 0.0
    )

    encoding_stats = detect_mojibake(text)

    return {
        "character_count": total_chars,
        "word_count": total_words,
        "arabic_char_count": arabic_chars,
        "arabic_ratio": arabic_ratio,
        "url_count": url_count,
        "repeated_word_ratio": repeated_word_ratio,
        "mojibake_detected": encoding_stats["is_suspicious"],
        "has_replacement_char": encoding_stats["replacement_chars"] > 0,
    }
