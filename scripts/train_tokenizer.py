
import argparse
import sys
from pathlib import Path

import yaml

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Tokenizer imports
from tokenizer.bpe import (
    INITIAL_VOCAB_SIZE,
    train_tokenizer_from_corpus,
    save_tokenizer,
)


def main():
    parser = argparse.ArgumentParser(
        description="Train Byte-Level BPE tokenizer on the training split ONLY."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "tokenizer.yaml",
        help="Path to tokenizer YAML config.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / "dia2_train.jsonl",
        help="Training-only corpus file (.jsonl or .txt). Never pass val/test!",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory for tokenizer artifacts.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Override target vocabulary size from config.",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=None,
        help="Override min_frequency from config.",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as file:
        tok_cfg = yaml.safe_load(file)["tokenizer"]

    target_vocab_size = args.vocab_size or tok_cfg["vocab_size"]
    min_frequency = args.min_frequency or tok_cfg["training"]["min_frequency"]
    show_progress = tok_cfg["training"].get("show_progress", True)
    output_dir = args.output_dir or (PROJECT_ROOT / tok_cfg["output"]["directory"])

    input_path = args.input
    if not input_path.exists():
        raise FileNotFoundError(
            f"Training corpus not found: {input_path}\n"
            "Generate splits first with: python data/split.py"
        )

    # Guard against accidentally training on validation or test data
    lower_name = input_path.name.lower()
    if "validation" in lower_name or "val" in lower_name or "test" in lower_name:
        raise ValueError(
            f"Refusing to train tokenizer on validation/test file: {input_path}"
        )

    print(f"Training tokenizer from: {input_path}")
    print(f"Target vocab size: {target_vocab_size}")
    print(f"Min frequency: {min_frequency}")
    print(f"Output directory: {output_dir}")

    vocab, merges = train_tokenizer_from_corpus(
        corpus_path=str(input_path),
        target_vocab_size=target_vocab_size,
        min_frequency=min_frequency,
        show_progress=show_progress,
    )

    assert len(vocab) == INITIAL_VOCAB_SIZE + len(merges)

    print("\nTokenizer training completed!")
    print("Actual vocabulary size:", len(vocab))
    print("Number of merges:", len(merges))
    if len(vocab) < target_vocab_size:
        print(
            f"WARNING: Actual vocab size ({len(vocab)}) is smaller than "
            f"target ({target_vocab_size}) because training data had fewer "
            f"frequent pairs (min_frequency={min_frequency})."
        )

    print("\nFirst 10 merges:")
    for index, pair in enumerate(merges[:10]):
        print(f"{index}: {pair}")

    save_tokenizer(
        vocab=vocab,
        merges=merges,
        output_dir=str(output_dir),
    )

    print("\nTokenizer artifacts saved to:", output_dir)


if __name__ == "__main__":
    main()
