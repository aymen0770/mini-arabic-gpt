from pathlib import Path
import re
import hashlib


# I find the main project folder (one folder above this file).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The raw text I start with, and the clean text I will save.
INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "corpus.txt"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "corpus_clean.txt"

# I remove documents that are too short or too long.
MIN_LENGTH = 20
MAX_LENGTH = 100000


def clean_text(text: str) -> str:
    """
    What I do: I clean one document.
    I fix spaces and new lines, but I keep the language
    and the punctuation as they are.
    """

    # I make all line endings the same ("\n").
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # I remove null characters (they are bad characters).
    text = text.replace("\x00", "")

    # I turn many spaces or tabs into one space.
    text = re.sub(r"[ \t]+", " ", text)

    # I turn 3 or more new lines into just 2.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # I remove spaces and new lines at the start and the end.
    return text.strip()


def load_documents(path: Path):
    """
    What I do: I read the raw file and cut it into documents.
    A blank line means a new document.
    """

    content = path.read_text(encoding="utf-8")

    # I split where there is an empty line.
    documents = re.split(r"\n\s*\n", content)

    return documents


def prepare_documents(documents):
    """
    What I do: I clean the documents, remove bad ones,
    and remove duplicates.
    I return only the good documents.
    """

    cleaned_documents = []

    # I keep a "fingerprint" (hash) of each document I saw.
    # If I see the same fingerprint again, it is a duplicate.
    seen_hashes = set()

    for document in documents:
        # I clean the document.
        cleaned = clean_text(document)

        # Too short, I skip it.
        if len(cleaned) < MIN_LENGTH:
            continue

        # Too long, I skip it.
        if len(cleaned) > MAX_LENGTH:
            continue

        # I make the fingerprint of this document.
        document_hash = hashlib.sha256(
            cleaned.encode("utf-8")
        ).hexdigest()

        # I saw this document before, so I skip it.
        if document_hash in seen_hashes:
            continue

        # New document: I remember it and I keep it.
        seen_hashes.add(document_hash)
        cleaned_documents.append(cleaned)

    return cleaned_documents


def main():
    """
    What I do: I run the full data preparation.
    I load the raw file, clean it, and save the clean file.
    """
    # If the raw file is missing, I stop with an error.
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {INPUT_FILE}"
        )

    # I make the output folder if it does not exist.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # I load and clean the documents.
    documents = load_documents(INPUT_FILE)
    cleaned_documents = prepare_documents(documents)

    # I save the clean documents with a blank line between them.
    OUTPUT_FILE.write_text(
        "\n\n".join(cleaned_documents),
        encoding="utf-8"
    )

    # I print numbers so I can check the result.
    print("Data preparation completed!")
    print("Original documents:", len(documents))
    print("Clean documents:", len(cleaned_documents))
    print("Output file:", OUTPUT_FILE)


# I run main() only when I start this file directly.
if __name__ == "__main__":
    main()