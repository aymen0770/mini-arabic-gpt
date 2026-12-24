
from enum import Enum


class QualityStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    REVIEW = "REVIEW"
    REJECTED = "REJECTED"


def classify_document(
    metrics,
    min_words=100,
    reject_below_words=30,
    min_arabic_ratio=0.30,
    max_url_count=10,
):
    reasons = []

    word_count = metrics["word_count"]
    arabic_ratio = metrics["arabic_ratio"]
    url_count = metrics["url_count"]

    if word_count == 0:
        return {
            "status": QualityStatus.REJECTED.value,
            "reasons": ["empty_or_no_words"],
        }

    if metrics.get("has_replacement_char", False):
        reasons.append("replacement_char_detected")

    if metrics.get("mojibake_detected", False):
        reasons.append("suspicious_encoding")

    if word_count < reject_below_words:
        return {
            "status": QualityStatus.REJECTED.value,
            "reasons": ["document_too_short"] + reasons,
        }

    if word_count < min_words:
        reasons.append("short_document_review")

    if arabic_ratio < min_arabic_ratio:
        reasons.append("low_arabic_ratio")

    if url_count > max_url_count:
        reasons.append("too_many_urls")

    if reasons:
        return {
            "status": QualityStatus.REVIEW.value,
            "reasons": reasons,
        }

    return {
        "status": QualityStatus.ACCEPTED.value,
        "reasons": [],
    }

