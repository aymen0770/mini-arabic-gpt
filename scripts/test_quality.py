
from data.quality import analyze_text_quality


def test_arabic_text_metrics():
    text = "اللغة العربية جميلة ومهمة."

    result = analyze_text_quality(text)

    assert result["character_count"] == len(text)
    assert result["word_count"] == 4
    assert result["arabic_char_count"] > 0
    assert 0 < result["arabic_ratio"] <= 1
    assert result["url_count"] == 0


def test_url_detection():
    text = "زوروا https://example.com لمعرفة المزيد."

    result = analyze_text_quality(text)

    assert result["url_count"] == 1


def test_repeated_word_detection():
    text = "العربية جميلة العربية مهمة"

    result = analyze_text_quality(text)

    assert result["repeated_word_ratio"] > 0


def test_empty_text():
    result = analyze_text_quality("")

    assert result["character_count"] == 0
    assert result["word_count"] == 0
    assert result["arabic_ratio"] == 0
    assert result["url_count"] == 0
    assert result["repeated_word_ratio"] == 0


def test_non_string_input():
    result = analyze_text_quality(None)

    assert result["character_count"] == 0
    assert result["word_count"] == 0
