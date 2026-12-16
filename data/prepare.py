
from pathlib import Path
import re
import hashlib


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "corpus.txt"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "corpus_clean.txt"

MIN_LENGTH = 20
MAX_LENGTH = 100000


def clean_text(text: str) -> str:
    """Clean a document while preserving its language and punctuation."""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Remove excessive spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Limit excessive consecutive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_documents(path: Path):
    """Load documents separated by blank lines."""

    content = path.read_text(encoding="utf-8")
    documents = re.split(r"\n\s*\n", content)

    return documents


def prepare_documents(documents):
    """Clean, filter and deduplicate documents."""

    cleaned_documents = []
    seen_hashes = set()

    for document in documents:
        cleaned = clean_text(document)

        if len(cleaned) < MIN_LENGTH:
            continue

        if len(cleaned) > MAX_LENGTH:
            continue

        document_hash = hashlib.sha256(
            cleaned.encode("utf-8")
        ).hexdigest()

        if document_hash in seen_hashes:
            continue

        seen_hashes.add(document_hash)
        cleaned_documents.append(cleaned)

    return cleaned_documents


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {INPUT_FILE}"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    documents = load_documents(INPUT_FILE)
    cleaned_documents = prepare_documents(documents)

    OUTPUT_FILE.write_text(
        "\n\n".join(cleaned_documents),
        encoding="utf-8"
    )

    print("Data preparation completed!")
    print("Original documents:", len(documents))
    print("Clean documents:", len(cleaned_documents))
    print("Output file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
