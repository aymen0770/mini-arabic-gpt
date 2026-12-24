from __future__ import annotations

from typing import Dict, List, Set, Tuple
from collections import Counter, defaultdict
import heapq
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
    show_progress: bool = False,
) -> Tuple[Dict[int, bytes], List[Tuple[int, int]]]:
    """
    What I do: I train the BPE tokenizer using an incremental pair-index
    and max-heap so only sequences/positions affected by each merge are updated.
    Produces the exact same merge order and vocabulary as naive full-recount BPE:
      1) highest pair frequency wins,
      2) lexicographically smallest pair breaks ties,
      3) left-to-right non-overlapping merges.

    I return the new vocabulary and the list of merges (in order).
    """
    if target_vocab_size < len(vocab):
        raise ValueError(
            f"target_vocab_size ({target_vocab_size}) must be >= "
            f"initial vocab size ({len(vocab)})."
        )
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1.")

    # Deduplicate identical sequences into weighted unique sequences.
    seq_weights: Dict[Tuple[int, ...], int] = Counter(
        tuple(seq) for seq in sequences if len(seq) >= 2
    )

    # Flatten all unique sequences into a single doubly-linked node array
    # so we only update local neighbors around merged occurrences.
    vals: List[int] = []
    prev_idx: List[int] = []
    next_idx: List[int] = []
    alive: List[bool] = []
    node_weight: List[int] = []

    pair_counts: Counter = Counter()
    pair_positions: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

    for seq_tuple, weight in seq_weights.items():
        base = len(vals)
        seq_len = len(seq_tuple)
        for offset, token_id in enumerate(seq_tuple):
            idx = base + offset
            vals.append(token_id)
            prev_idx.append(idx - 1 if offset > 0 else -1)
            next_idx.append(idx + 1 if offset < seq_len - 1 else -1)
            alive.append(True)
            node_weight.append(weight)

        for offset in range(seq_len - 1):
            idx = base + offset
            pair = (seq_tuple[offset], seq_tuple[offset + 1])
            pair_counts[pair] += weight
            pair_positions[pair].add(idx)

    # Max-heap via (-count, pair) so highest count and lexicographically
    # smallest pair on ties is always at the top.
    heap: List[Tuple[int, Tuple[int, int]]] = [
        (-count, pair) for pair, count in pair_counts.items() if count > 0
    ]
    heapq.heapify(heap)

    merges: List[Tuple[int, int]] = []
    next_new_id = max(vocab) + 1

    progress = tqdm(
        total=target_vocab_size - len(vocab),
        desc="Training BPE",
        disable=not show_progress,
    )

    def _dec_pair(
        pair: Tuple[int, int],
        pos: int,
        weight: int,
        dirty: Set[Tuple[int, int]],
    ) -> None:
        new_count = pair_counts[pair] - weight
        if new_count <= 0:
            pair_counts.pop(pair, None)
        else:
            pair_counts[pair] = new_count
            dirty.add(pair)
        pos_set = pair_positions.get(pair)
        if pos_set is not None:
            pos_set.discard(pos)

    def _inc_pair(
        pair: Tuple[int, int],
        pos: int,
        weight: int,
        dirty: Set[Tuple[int, int]],
    ) -> None:
        new_count = pair_counts.get(pair, 0) + weight
        pair_counts[pair] = new_count
        pair_positions[pair].add(pos)
        dirty.add(pair)

    try:
        while len(vocab) < target_vocab_size:
            best_pair = None
            best_count = 0

            while heap:
                neg_count, candidate = heapq.heappop(heap)
                current_count = pair_counts.get(candidate, 0)
                if current_count > 0 and -neg_count == current_count:
                    best_pair = candidate
                    best_count = current_count
                    break

            if best_pair is None or best_count < min_frequency:
                break

            new_token_id = next_new_id
            next_new_id += 1

            left_id, right_id = best_pair
            vocab[new_token_id] = vocab[left_id] + vocab[right_id]

            dirty_pairs: Set[Tuple[int, int]] = set()

            # Process occurrences in ascending node-index order to preserve
            # exact left-to-right non-overlapping merge semantics.
            positions = sorted(pair_positions.pop(best_pair, ()))
            for i in positions:
                if not alive[i]:
                    continue
                r = next_idx[i]
                if r == -1 or not alive[r]:
                    continue
                if vals[i] != left_id or vals[r] != right_id:
                    continue

                w = node_weight[i]
                l = prev_idx[i]
                rr = next_idx[r]

                # Remove old pairs involving (l, i), (i, r), and (r, rr)
                if l != -1 and alive[l]:
                    _dec_pair((vals[l], left_id), l, w, dirty_pairs)
                _dec_pair(best_pair, i, w, dirty_pairs)
                if rr != -1 and alive[rr]:
                    _dec_pair((right_id, vals[rr]), r, w, dirty_pairs)

                # Merge nodes i and r into node i
                vals[i] = new_token_id
                alive[r] = False
                next_idx[i] = rr
                if rr != -1:
                    prev_idx[rr] = i

                # Add new pairs involving (l, i) and (i, rr)
                if l != -1 and alive[l]:
                    _inc_pair((vals[l], new_token_id), l, w, dirty_pairs)
                if rr != -1 and alive[rr]:
                    _inc_pair((new_token_id, vals[rr]), i, w, dirty_pairs)

            # Clean up any residual count for best_pair and push updated pairs once
            pair_counts.pop(best_pair, None)
            dirty_pairs.discard(best_pair)
            for pair in dirty_pairs:
                cnt = pair_counts.get(pair, 0)
                if cnt > 0:
                    heapq.heappush(heap, (-cnt, pair))

            merges.append(best_pair)
            progress.update(1)
    finally:
        progress.close()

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


def load_corpus_from_jsonl(path: str, text_field: str = "text") -> List[str]:
    """Read non-empty document texts from a UTF-8 JSONL file."""
    corpus_path = Path(path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    samples = []
    with corpus_path.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get(text_field, "")
            if isinstance(text, str) and text.strip():
                samples.append(text)

    if not samples:
        raise ValueError("JSONL corpus is empty.")

    return samples


def train_tokenizer_from_samples(
    samples: List[str],
    target_vocab_size: int = 8192,
    min_frequency: int = 2,
    show_progress: bool = True,
) -> Tuple[Dict[int, bytes], List[Tuple[int, int]]]:
    """Train Byte-Level BPE directly from a list of text samples."""
    if not samples:
        raise ValueError("Cannot train tokenizer on empty samples.")
    sequences = corpus_to_sequences(samples)
    vocab = build_initial_vocab()
    return train_bpe(
        sequences=sequences,
        vocab=vocab,
        target_vocab_size=target_vocab_size,
        min_frequency=min_frequency,
        show_progress=show_progress,
    )


def train_tokenizer_from_corpus(
    corpus_path: str,
    target_vocab_size: int = 8192,
    min_frequency: int = 2,
    show_progress: bool = True,
    text_field: str = "text",
) -> Tuple[Dict[int, bytes], List[Tuple[int, int]]]:
    """
    What I do: I do everything in one function.
    I load the file (.txt or .jsonl), make the sequences, and train BPE.
    I also show a progress bar.
    """
    path = Path(corpus_path)
    if path.suffix.lower() == ".jsonl":
        samples = load_corpus_from_jsonl(str(path), text_field=text_field)
    else:
        samples = load_corpus(str(path))

    return train_tokenizer_from_samples(
        samples=samples,
        target_vocab_size=target_vocab_size,
        min_frequency=min_frequency,
        show_progress=show_progress,
    )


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
    if len(vocab) != INITIAL_VOCAB_SIZE + len(merges):
        raise ValueError(
            f"Inconsistent tokenizer state: len(vocab)={len(vocab)} "
            f"!= {INITIAL_VOCAB_SIZE} + len(merges)={len(merges)}."
        )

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

    if config.get("vocab_size") != len(vocab):
        raise ValueError(
            f"Tokenizer config vocab_size ({config.get('vocab_size')}) "
            f"does not match vocab.json length ({len(vocab)})."
        )
    if config.get("num_merges") != len(merges):
        raise ValueError(
            f"Tokenizer config num_merges ({config.get('num_merges')}) "
            f"does not match merges.txt length ({len(merges)})."
        )
    if len(vocab) != INITIAL_VOCAB_SIZE + len(merges):
        raise ValueError(
            f"Tokenizer vocab length ({len(vocab)}) != "
            f"{INITIAL_VOCAB_SIZE} + num_merges ({len(merges)})."
        )

    return vocab, merges, config


def encode(
    text: str,
    merges: List[Tuple[int, int]],
    merge_ranks: Dict[Tuple[int, int], int] | None = None,
) -> List[int]:
    """
    What I do: I change text into token IDs.
    First I make byte tokens. Then I repeatedly apply the
    lowest-rank merge present in the sequence, producing the
    exact same result as applying all merges sequentially.
    """
    # I check that the input is a string.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text:
        return []

    # text -> bytes -> token IDs
    sequence = bytes_to_ids(text_to_bytes(text))

    if not merges or len(sequence) < 2:
        return sequence

    if merge_ranks is None:
        merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

    while len(sequence) >= 2:
        best_pair = None
        best_rank = None

        for i in range(len(sequence) - 1):
            pair = (sequence[i], sequence[i + 1])
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair

        if best_pair is None:
            break

        sequence = merge_pair(
            sequence,
            best_pair,
            INITIAL_VOCAB_SIZE + best_rank,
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
        self.vocab = vocab if vocab is not None else build_initial_vocab()
        self.merges = merges if merges is not None else []
        self.config = config if config is not None else {}
        self._merge_ranks = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    def validate(self) -> None:
        if self.vocab.get(PAD_ID) != b"<PAD>":
            raise ValueError(f"PAD token ID {PAD_ID} mismatch.")
        if self.vocab.get(UNK_ID) != b"<UNK>":
            raise ValueError(f"UNK token ID {UNK_ID} mismatch.")
        if self.vocab.get(BOS_ID) != b"<BOS>":
            raise ValueError(f"BOS token ID {BOS_ID} mismatch.")
        if self.vocab.get(EOS_ID) != b"<EOS>":
            raise ValueError(f"EOS token ID {EOS_ID} mismatch.")
        for b in range(BYTE_VOCAB_SIZE):
            tid = BYTE_TOKEN_START + b
            if self.vocab.get(tid) != bytes([b]):
                raise ValueError(f"Byte token ID {tid} mismatch.")
        if len(self.vocab) != INITIAL_VOCAB_SIZE + len(self.merges):
            raise ValueError(
                f"vocab_size ({len(self.vocab)}) != "
                f"{INITIAL_VOCAB_SIZE} + len(merges) ({len(self.merges)})."
            )

    def encode(self, text: str) -> List[int]:
        # I turn text into token IDs.
        return encode(text, self.merges, merge_ranks=self._merge_ranks)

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
