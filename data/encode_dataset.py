from pathlib import Path
import sys
import json

# I find the main project folder (one folder above this file).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# I add the project folder to Python's search path,
# so I can import my tokenizer below.
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import ByteLevelBPETokenizer


# Folder where I saved the trained tokenizer.
ARTIFACTS_DIR = PROJECT_ROOT / "tokenizer" / "artifacts"

# Folder where the text splits are.
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

# Folder where I will save the token IDs.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# The three files I want to encode.
SPLIT_FILES = [
    "train.txt",
    "validation.txt",
    "test.txt",
]


def main():
    """
    What I do: I turn each text split into token IDs and save it.
    Steps:
      1) load the trained tokenizer,
      2) read each split file,
      3) encode the text into token IDs,
      4) save the IDs as a JSON file.
    """
    # Step 1: I load the tokenizer I trained before.
    tokenizer = ByteLevelBPETokenizer.load(
        str(ARTIFACTS_DIR)
    )

    # I make the output folder if it does not exist.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for filename in SPLIT_FILES:
        input_path = SPLITS_DIR / filename

        # If the split file is missing, I stop with an error.
        if not input_path.exists():
            raise FileNotFoundError(input_path)

        # Step 2: I read the whole text.
        text = input_path.read_text(encoding="utf-8")

        # Step 3: I encode the text into token IDs.
        token_ids = tokenizer.encode(text)

        # train.txt -> train.json
        output_name = filename.replace(".txt", ".json")
        output_path = PROCESSED_DIR / output_name

        # Step 4: I save the token IDs as JSON.
        output_path.write_text(
            json.dumps(token_ids, ensure_ascii=False),
            encoding="utf-8"
        )

        # I print some numbers so I can check the result.
        print(f"{filename}:")
        print("  Characters:", len(text))
        print("  Tokens:", len(token_ids))
        print("  Saved to:", output_path)


# I run main() only when I start this file directly.
if __name__ == "__main__":
    main()