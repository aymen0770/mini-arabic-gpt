
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.split import load_documents, split_documents, INPUT_FILE


documents = load_documents(INPUT_FILE)

train_docs, validation_docs, test_docs = split_documents(
    documents
)

# 1. Check that no documents were lost
all_split_docs = train_docs + validation_docs + test_docs

assert len(all_split_docs) == len(documents), (
    "Some documents were lost!"
)

# 2. Check that no documents were duplicated
assert len(all_split_docs) == len(set(all_split_docs)), (
    "Duplicate documents found between splits!"
)

# 3. Check that all splits are non-empty
assert len(train_docs) > 0
assert len(validation_docs) > 0
assert len(test_docs) > 0

# 4. Check reproducibility
second_split = split_documents(documents)

assert train_docs == second_split[0]
assert validation_docs == second_split[1]
assert test_docs == second_split[2]

print("Document preservation: PASSED")
print("No duplicates between splits: PASSED")
print("All splits are non-empty: PASSED")
print("Reproducibility: PASSED")

print("\nAll data splitting tests passed!")
