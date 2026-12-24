from data.split import drop_rejected


def test_drop_rejected_keeps_accepted_and_review():
    records = [
        {"text": "a", "classification": {"status": "ACCEPTED"}},
        {"text": "b", "classification": {"status": "REVIEW"}},
        {"text": "c", "classification": {"status": "REJECTED"}},
        {"text": "d"},
    ]

    assert [r["text"] for r in drop_rejected(records)] == ["a", "b", "d"]
