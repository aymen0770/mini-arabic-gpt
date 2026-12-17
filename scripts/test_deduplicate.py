
from data.deduplicate import deduplicate_lines


def test_removes_exact_duplicate_lines():
    text = "مرحبا\nالعربية جميلة\nمرحبا"
    result, removed = deduplicate_lines(text)

    assert result == "مرحبا\nالعربية جميلة"
    assert removed == 1


def test_preserves_line_order():
    text = "الأول\nالثاني\nالثالث"
    result, removed = deduplicate_lines(text)

    assert result == text
    assert removed == 0


def test_preserves_empty_lines():
    text = "الأول\n\nالثاني"
    result, removed = deduplicate_lines(text)

    assert result == text
    assert removed == 0


def test_keeps_similar_but_different_lines():
    text = "العربية جميلة\nالعربية جميلة جدا"
    result, removed = deduplicate_lines(text)

    assert result == text
    assert removed == 0


def test_empty_text():
    result, removed = deduplicate_lines("")

    assert result == ""
    assert removed == 0
