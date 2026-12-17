
from data.filtering import classify_document


def make_metrics(
    word_count=200,
    arabic_ratio=0.80,
    url_count=0,
    repeated_word_ratio=0.10,
):
    return {
        "word_count": word_count,
        "arabic_ratio": arabic_ratio,
        "url_count": url_count,
        "repeated_word_ratio": repeated_word_ratio,
    }


def test_accepted_document():
    result = classify_document(make_metrics())

    assert result["status"] == "ACCEPTED"
    assert result["reasons"] == []


def test_rejected_empty_document():
    result = classify_document(make_metrics(word_count=0))

    assert result["status"] == "REJECTED"
    assert "empty_or_no_words" in result["reasons"]


def test_rejected_short_document():
    result = classify_document(make_metrics(word_count=20))

    assert result["status"] == "REJECTED"
    assert "document_too_short" in result["reasons"]


def test_review_low_arabic_ratio():
    result = classify_document(
        make_metrics(arabic_ratio=0.10)
    )

    assert result["status"] == "REVIEW"
    assert "low_arabic_ratio" in result["reasons"]


def test_review_too_many_urls():
    result = classify_document(
        make_metrics(url_count=15)
    )

    assert result["status"] == "REVIEW"
    assert "too_many_urls" in result["reasons"]


def test_high_word_repetition_does_not_cause_review():
    result = classify_document(
        make_metrics(repeated_word_ratio=0.70)
    )

    assert result["status"] == "ACCEPTED"
    assert result["reasons"] == []


def test_very_short_document_is_rejected():
    result = classify_document(make_metrics(word_count=20))

    assert result["status"] == "REJECTED"


def test_short_document_needs_review():
    result = classify_document(make_metrics(word_count=80))

    assert result["status"] == "REVIEW"
    assert "short_document_review" in result["reasons"]

