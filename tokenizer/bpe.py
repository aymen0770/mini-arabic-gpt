
from __future__ import annotations

from typing import Dict, List, Tuple
from collections import Counter
from tqdm import tqdm
import json
from pathlib import Path

# Special token IDs
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

# Byte token configuration
BYTE_TOKEN_START = 4
BYTE_VOCAB_SIZE = 256

# Initial vocabulary size:
# 4 special tokens + 256 byte tokens
INITIAL_VOCAB_SIZE = 260






def text_to_bytes(text: str) -> bytes:
    """
    Convert text into UTF-8 bytes.

    No normalization is applied.
    Original text representation is preserved.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    return text.encode("utf-8")




def bytes_to_ids(data: bytes) -> List[int]:
    """
    Map each byte value (0-255) to its token ID (4-259).
    """
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    return [
        BYTE_TOKEN_START + byte_value
        for byte_value in data
    ]



def build_initial_vocab() -> Dict[int, bytes]:
    """
    Build the initial vocabulary:
    4 special tokens + 256 byte tokens.
    """
    vocab: Dict[int, bytes] = {
        PAD_ID: b"<PAD>",
        UNK_ID: b"<UNK>",
        BOS_ID: b"<BOS>",
        EOS_ID: b"<EOS>",
    }

    for byte_value in range(BYTE_VOCAB_SIZE):
        token_id = BYTE_TOKEN_START + byte_value
        vocab[token_id] = bytes([byte_value])

    return vocab



from collections import Counter


def count_pairs(
    sequences: List[List[int]]
) -> Counter:
    """
    Count frequencies of adjacent token pairs
    across all token sequences.
    """
    pair_counts = Counter()

    for sequence in sequences:
        for i in range(len(sequence) - 1):
            pair = (sequence[i], sequence[i + 1])
            pair_counts[pair] += 1

    return pair_counts



def select_best_pair(
    pair_counts: Counter
) -> Tuple[int, int] | None:
    """
    Select the most frequent adjacent pair.

    Returns None if no pairs exist.
    In case of ties, selects the lexicographically
    smallest pair for deterministic behavior.
    """
    if not pair_counts:
        return None

    return min(
        pair_counts,
        key=lambda pair: (-pair_counts[pair], pair)
    )




def merge_pair(
    sequence: List[int],
    pair: Tuple[int, int],
    new_token_id: int,
) -> List[int]:
    """
    Replace non-overlapping occurrences of pair
    with new_token_id, scanning from left to right.
    """
    merged = []
    i = 0

    while i < len(sequence):
        if (
            i < len(sequence) - 1
            and (sequence[i], sequence[i + 1]) == pair
        ):
            merged.append(new_token_id)
            i += 2
        else:
            merged.append(sequence[i])
            i += 1

    return merged




def train_bpe(
    sequences: List[List[int]],
    vocab: Dict[int, bytes],
    target_vocab_size: int,
    min_frequency: int = 2,
) -> Tuple[Dict[int, bytes], List[Tuple[int, int]]]:
    """
    Train Byte-Level BPE using greedy pair merging.

    Returns:
        vocab: Updated vocabulary.
        merges: Ordered list of merged token pairs.
    """
    sequences = [sequence.copy() for sequence in sequences]
    merges = []

    while len(vocab) < target_vocab_size:
        pair_counts = count_pairs(sequences)

        best_pair = select_best_pair(pair_counts)

        if best_pair is None:
            break

        if pair_counts[best_pair] < min_frequency:
            break

        new_token_id = max(vocab) + 1

        left_id, right_id = best_pair

        # Create the byte representation of the new token.
        vocab[new_token_id] = (
            vocab[left_id] + vocab[right_id]
        )

        # Update all corpus sequences.
        sequences = [
            merge_pair(sequence, best_pair, new_token_id)
            for sequence in sequences
        ]

        merges.append(best_pair)

    return vocab, merges




def load_corpus(path: str) -> List[str]:
    """
    Load a UTF-8 text corpus.
    Each non-empty line is treated as one text sample.
    """
    from pathlib import Path

    corpus_path = Path(path)

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}"
        )

    text = corpus_path.read_text(encoding="utf-8")

    samples = [
        line
        for line in text.splitlines()
        if line.strip()
    ]

    if not samples:
        raise ValueError("Corpus is empty.")

    return samples




def corpus_to_sequences(
    samples: List[str]
) -> List[List[int]]:
    """
    Convert text samples into initial byte-token sequences.
    """
    sequences = []

    for sample in samples:
        byte_data = text_to_bytes(sample)
        token_ids = bytes_to_ids(byte_data)
        sequences.append(token_ids)

    return sequences




def train_tokenizer_from_corpus(
    corpus_path: str,
    target_vocab_size: int = 8192,
    min_frequency: int = 2,
    show_progress: bool = True,
) -> Tuple[Dict[int, bytes], List[Tuple[int, int]]]:
    """
    Load a text corpus and train Byte-Level BPE.
    """
    samples = load_corpus(corpus_path)
    sequences = corpus_to_sequences(samples)

    vocab = build_initial_vocab()

    merges = []

    progress = tqdm(
        total=target_vocab_size - len(vocab),
        desc="Training BPE",
        disable=not show_progress,
    )

    while len(vocab) < target_vocab_size:
        pair_counts = count_pairs(sequences)

        best_pair = select_best_pair(pair_counts)

        if best_pair is None:
            break

        if pair_counts[best_pair] < min_frequency:
            break

        new_token_id = max(vocab) + 1

        left_id, right_id = best_pair

        vocab[new_token_id] = (
            vocab[left_id] + vocab[right_id]
        )

        sequences = [
            merge_pair(sequence, best_pair, new_token_id)
            for sequence in sequences
        ]

        merges.append(best_pair)
        progress.update(1)

    progress.close()

    return vocab, merges




def save_tokenizer(
    vocab: Dict[int, bytes],
    merges: List[Tuple[int, int]],
    output_dir: str,
) -> None:
    """
    Save vocabulary, ordered merges, and tokenizer config.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save vocabulary as token ID -> hex bytes.
    vocab_data = {
        str(token_id): token_bytes.hex()
        for token_id, token_bytes in vocab.items()
    }

    with open(
        output_path / "vocab.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            vocab_data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # Save merges in their exact training order.
    with open(
        output_path / "merges.txt",
        "w",
        encoding="utf-8",
    ) as file:
        for left_id, right_id in merges:
            file.write(f"{left_id} {right_id}\n")

    # Save configuration.
    config = {
        "algorithm": "byte-level-bpe",
        "vocab_size": len(vocab),
        "num_merges": len(merges),
        "special_tokens": {
            "PAD": PAD_ID,
            "UNK": UNK_ID,
            "BOS": BOS_ID,
            "EOS": EOS_ID,
        },
        "byte_token_start": BYTE_TOKEN_START,
        "byte_vocab_size": BYTE_VOCAB_SIZE,
    }

    with open(
        output_path / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, indent=2)




def load_tokenizer(
    input_dir: str,
) -> Tuple[Dict[int, bytes], List[Tuple[int, int]], dict]:
    """
    Load vocabulary, ordered merges, and config.
    """
    input_path = Path(input_dir)

    vocab_file = input_path / "vocab.json"
    merges_file = input_path / "merges.txt"
    config_file = input_path / "config.json"

    for file_path in (vocab_file, merges_file, config_file):
        if not file_path.exists():
            raise FileNotFoundError(
                f"Tokenizer artifact not found: {file_path}"
            )

    # Load vocabulary.
    with open(vocab_file, "r", encoding="utf-8") as file:
        vocab_data = json.load(file)

    vocab = {
        int(token_id): bytes.fromhex(hex_value)
        for token_id, hex_value in vocab_data.items()
    }

    # Load merges in their original order.
    merges = []

    with open(merges_file, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            left_id, right_id = map(int, line.split())
            merges.append((left_id, right_id))

    # Load configuration.
    with open(config_file, "r", encoding="utf-8") as file:
        config = json.load(file)

    return vocab, merges, config



def encode(
    text: str,
    merges: List[Tuple[int, int]],
) -> List[int]:
    """
    Encode text using the trained BPE merge order.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Convert text into initial byte token IDs.
    sequence = bytes_to_ids(text_to_bytes(text))

    # Apply merges in their exact training order.
    for merge_rank, pair in enumerate(merges):
        new_token_id = INITIAL_VOCAB_SIZE + merge_rank

        sequence = merge_pair(
            sequence,
            pair,
            new_token_id,
        )

    return sequence



def decode(
    token_ids: List[int],
    vocab: Dict[int, bytes],
) -> str:
    """
    Decode token IDs into text.

    Concatenate all token bytes first,
    then decode the complete UTF-8 sequence.
    """
    byte_sequence = bytearray()

    special_ids = {
        PAD_ID,
        UNK_ID,
        BOS_ID,
        EOS_ID,
    }

    for token_id in token_ids:
        if token_id in special_ids:
            continue

        if token_id not in vocab:
            raise ValueError(
                f"Unknown token ID: {token_id}"
            )

        byte_sequence.extend(vocab[token_id])

    return bytes(byte_sequence).decode(
        "utf-8",
        errors="strict",
    )



class ByteLevelBPETokenizer:
    """A simple byte-level BPE tokenizer."""

    def __init__(self, vocab=None, merges=None, config=None):
        self.vocab = vocab or build_initial_vocab()
        self.merges = merges or []
        self.config = config or {}

    def encode(self, text: str) -> List[int]:
        return encode(text, self.merges)

    def decode(self, token_ids: List[int]) -> str:
        return decode(token_ids, self.vocab)

    def save(self, output_dir: str) -> None:
        save_tokenizer(
            vocab=self.vocab,
            merges=self.merges,
            output_dir=output_dir,
        )

    @classmethod
    def load(cls, input_dir: str):
        vocab, merges, config = load_tokenizer(input_dir)
        return cls(
            vocab=vocab,
            merges=merges,
            config=config,
        )
