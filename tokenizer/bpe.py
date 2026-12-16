from __future__ import annotations

from typing import Dict, List, Tuple
from collections import Counter
from tqdm import tqdm
import json
from pathlib import Path

# ============================================================
# Special tokens
# I give each special token a fixed number (ID).
# ============================================================
PAD_ID = 0  # padding (to make sequences the same length)
UNK_ID = 1  # unknown token
BOS_ID = 2  # beginning of sentence
EOS_ID = 3  # end of sentence

# ============================================================
# Byte tokens
# A byte is a number from 0 to 255. I have 256 byte tokens.
# ============================================================
BYTE_TOKEN_START = 4      # byte tokens start after the 4 special tokens
BYTE_VOCAB_SIZE = 256     # number of possible bytes

# Start size of my vocabulary: 4 special + 256 bytes = 260
INITIAL_VOCAB_SIZE = 260


def text_to_bytes(text: str) -> bytes:
    """
    What I do: I turn text into UTF-8 bytes.
    I do not change or clean the text.
    """
    # I check that the input is really a string.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # I encode the text to bytes.
    return text.encode("utf-8")


def bytes_to_ids(data: bytes) -> List[int]:
    """
    What I do: I change each byte (0-255) into a token ID (4-259).
    I just add 4 to every byte.
    """
    # I check that the input is bytes.
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    # For every byte, I make its token ID.
    return [
        BYTE_TOKEN_START + byte_value
        for byte_value in data
    ]


def build_initial_vocab() -> Dict[int, bytes]:
    """
    What I do: I build the first vocabulary.
    It has 4 special tokens and 256 byte tokens.
    The vocabulary maps: token ID -> bytes.
    """
    # First, I add the special tokens.
    vocab: Dict[int, bytes] = {
        PAD_ID: b"<PAD>",
        UNK_ID: b"<UNK>",
        BOS_ID: b"<BOS>",
        EOS_ID: b"<EOS>",
    }

    # Then, I add one token for each byte value.
    for byte_value in range(BYTE_VOCAB_SIZE):
        token_id = BYTE_TOKEN_START + byte_value
        vocab[token_id] = bytes([byte_value])

    return vocab


from collections import Counter


def count_pairs(
    sequences: List[List[int]]
) -> Counter:
    """
    What I do: I count how many times each pair of
    neighbor tokens appears in all the sequences.
    Example: [5, 6, 5, 6] -> pair (5, 6) appears 2 times.
    """
    pair_counts = Counter()

    # I go through every sequence.
    for sequence in sequences:
        # I look at each token and the token next to it.
        for i in range(len(sequence) - 1):
            pair = (sequence[i], sequence[i + 1])
            pair_counts[pair] += 1

    return pair_counts


def select_best_pair(
    pair_counts: Counter
) -> Tuple[int, int] | None:
    """
    What I do: I pick the pair that appears the most.
    If there is a tie, I pick the smallest pair,
    so the result is always the same.
    If there are no pairs, I return None.
    """
    # No pairs, nothing to pick.
    if not pair_counts:
        return None

    # -count means the biggest count comes first.
    # Then the pair itself breaks the tie.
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
    What I do: I look for the pair inside one sequence
    and replace it with one new token.
    I go from left to right and I do not overlap.
    Example: [5, 6, 7] with pair (5, 6) and new id 300
    -> [300, 7]

    -> [300, 7]
    """
    merged = []
    i = 0

    while i < len(sequence):
        # If the current two tokens are my pair,
        # I put the new token and skip both.
        if (
            i < len(sequence) - 1
            and (sequence[i], sequence[i + 1]) == pair
        ):
            merged.append(new_token_id)
            i += 2
        else:
            # Otherwise, I keep the token as it is.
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
    What I do: I train the BPE tokenizer.
    I repeat these steps:
      1) count the pairs,
      2) pick the best pair,
      3) merge it into a new token.
    I stop when the vocabulary is big enough,
    or when the best pair is too rare.

    I return the new vocabulary and the list of merges (in order).

    """
    # I copy the sequences so I do not change the original ones.
    sequences = [sequence.copy() for sequence in sequences]
    merges = []

    while len(vocab) < target_vocab_size:
        # Step 1: count the pairs.
        pair_counts = count_pairs(sequences)

        # Step 2: pick the best pair.
        best_pair = select_best_pair(pair_counts)

        # No pair left, I stop.
        if best_pair is None:
            break

        # The best pair is too rare, I stop.
        if pair_counts[best_pair] < min_frequency:
            break

        # My new token gets the next free ID.
        new_token_id = max(vocab) + 1

        left_id, right_id = best_pair

        # The new token's bytes = left bytes + right bytes.
        vocab[new_token_id] = (
            vocab[left_id] + vocab[right_id]
        )

        # Step 3: I merge the pair in all sequences.
        sequences = [
            merge_pair(sequence, best_pair, new_token_id)
            for sequence in sequences
        ]

        # I remember this merge (the order is important).
        merges.append(best_pair)

    return vocab, merges


def load_corpus(path: str) -> List[str]:
    """
    What I do: I read a text file (UTF-8).
    Each line that is not empty is one sample.
    """
    from pathlib import Path

    corpus_path = Path(path)

    # If the file is not there, I raise an error.
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}"
        )

    # I read the whole file as text.
    text = corpus_path.read_text(encoding="utf-8")

    # I keep only the lines that have some text.
    samples = [
        line
        for line in text.splitlines()
        if line.strip()
    ]

    # If nothing is left, the corpus is empty.
    if not samples:
        raise ValueError("Corpus is empty.")

    return samples


def corpus_to_sequences(
    samples: List[str]
) -> List[List[int]]:
    """
    What I do: I change every text sample into
    a list of byte token IDs (the starting point for training).
    """
    sequences = []

    for sample in samples:
        # text -> bytes -> token IDs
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
    What I do: I do everything in one function.
    I load the file, make the sequences, and train BPE.
    I also show a progress bar.
    """
    # I load the text and turn it into token IDs.
    samples = load_corpus(corpus_path)
    sequences = corpus_to_sequences(samples)

    # I start with the basic vocabulary.
    vocab = build_initial_vocab()

    merges = []

    # The progress bar shows how many merges I still need.
    progress = tqdm(
        total=target_vocab_size - len(vocab),
        desc="Training BPE",
        disable=not show_progress,
    )

    while len(vocab) < target_vocab_size:
        # I count the pairs.
        pair_counts = count_pairs(sequences)

        # I pick the best pair.
        best_pair = select_best_pair(pair_counts)

        # No pairs, I stop.
        if best_pair is None:
            break

        # Too rare, I stop.
        if pair_counts[best_pair] < min_frequency:
            break

        # New token ID.
        new_token_id = max(vocab) + 1

        left_id, right_id = best_pair

        # I save the bytes of the new token.
        vocab[new_token_id] = (
            vocab[left_id] + vocab[right_id]
        )

        # I merge the pair everywhere.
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
    What I do: I save the tokenizer to a folder.
    I make 3 files:
      - vocab.json  (the vocabulary)
      - merges.txt  (the merges, in order)
      - config.json (the settings)
    """
    # I create the folder if it is not there.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # I save the vocabulary as: token ID -> bytes in hex.
    # (Hex is safe because some bytes are not readable text.)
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

    # I save the merges, one pair per line, in the same training order.
    with open(
        output_path / "merges.txt",
        "w",
        encoding="utf-8",
    ) as file:
        for left_id, right_id in merges:
            file.write(f"{left_id} {right_id}\n")

    # I save some basic information about the tokenizer.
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
    What I do: I load a saved tokenizer from a folder.
    I read vocab.json, merges.txt and config.json.
    """
    input_path = Path(input_dir)

    vocab_file = input_path / "vocab.json"
    merges_file = input_path / "merges.txt"
    config_file = input_path / "config.json"

    # I check that all 3 files exist.
    for file_path in (vocab_file, merges_file, config_file):
        if not file_path.exists():
            raise FileNotFoundError(
                f"Tokenizer artifact not found: {file_path}"
            )

    # I read the vocabulary and turn hex back into bytes.
    with open(vocab_file, "r", encoding="utf-8") as file:
        vocab_data = json.load(file)

    vocab = {
        int(token_id): bytes.fromhex(hex_value)
        for token_id, hex_value in vocab_data.items()
    }

    # I read the merges in the same order as they were saved.
    merges = []

    with open(merges_file, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            # I skip empty lines.
            if not line:
                continue

            left_id, right_id = map(int, line.split())
            merges.append((left_id, right_id))

    # I read the settings.
    with open(config_file, "r", encoding="utf-8") as file:
        config = json.load(file)

    return vocab, merges, config


def encode(
    text: str,
    merges: List[Tuple[int, int]],
) -> List[int]:
    """
    What I do: I change text into token IDs.
    First I make byte tokens. Then I apply the merges
    one by one, in the same order as training.
    """
    # I check that the input is a string.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # text -> bytes -> token IDs
    sequence = bytes_to_ids(text_to_bytes(text))

    # I apply each merge in order.
    for merge_rank, pair in enumerate(merges):
        # The first merge got ID 260, the second 261, and so on.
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
    What I do: I change token IDs back into text.
    I join all the bytes first, then I decode them
    as UTF-8 one time at the end.
    (This is important because one letter can use many bytes.)
    """
    byte_sequence = bytearray()

    # Special tokens are not real text, so I skip them.
    special_ids = {
        PAD_ID,
        UNK_ID,
        BOS_ID,
        EOS_ID,
    }

    for token_id in token_ids:
        if token_id in special_ids:
            continue

        # If the ID is not in my vocabulary, I raise an error.
        if token_id not in vocab:
            raise ValueError(
                f"Unknown token ID: {token_id}"
            )

        # I add the bytes of this token.
        byte_sequence.extend(vocab[token_id])

    # I decode all the bytes to text.
    # "strict" means I raise an error if the bytes are not valid UTF-8.
    return bytes(byte_sequence).decode(
        "utf-8",
        errors="strict",
    )


class ByteLevelBPETokenizer:
    """
    What I am: a simple tokenizer class.
    I put all the functions above in one easy object.
    """

    def __init__(self, vocab=None, merges=None, config=None):
        # I start with the basic vocabulary if none is given.
        self.vocab = vocab or build_initial_vocab()
        self.merges = merges or []
        self.config = config or {}

    def encode(self, text: str) -> List[int]:
        # I turn text into token IDs.
        return encode(text, self.merges)

    def decode(self, token_ids: List[int]) -> str:
        # I turn token IDs back into text.
        return decode(token_ids, self.vocab)

    def save(self, output_dir: str) -> None:
        # I save the tokenizer to a folder.
        save_tokenizer(
            vocab=self.vocab,
            merges=self.merges,
            output_dir=output_dir,
        )

    @classmethod
    def load(cls, input_dir: str):
        # I load a saved tokenizer and return a new object.
        vocab, merges, config = load_tokenizer(input_dir)
        return cls(
            vocab=vocab,
            merges=merges,
            config=config,
        )
