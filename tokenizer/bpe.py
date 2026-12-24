from __future__ import annotations

from typing import Dict, List, Set, Tuple
from array import array
from collections import Counter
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
    What I do: I train the BPE tokenizer using compact typed arrays and
    intrusive per-pair doubly linked lists with a max-heap so only
    occurrences affected by each merge are updated in O(1) time and fixed
    memory (no stale pair positions retained).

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

    MAX_INT32 = 2_147_483_647
    MAX_UINT32 = 4_294_967_295

    if array("i").itemsize < 4 or array("I").itemsize < 4:
        raise RuntimeError(
            "Platform array('i') / array('I') must be at least 32 bits."
        )

    next_new_id = max(vocab) + 1
    if next_new_id + (target_vocab_size - len(vocab)) > MAX_UINT32:
        raise OverflowError(
            "Vocabulary token IDs exceed unsigned 32-bit array('I') range."
        )

    # Deduplicate identical sequences into weighted unique sequences.
    seq_weights: Dict[Tuple[int, ...], int] = Counter(
        tuple(seq) for seq in sequences if len(seq) >= 2
    )

    total_nodes = 0
    for seq_tuple, weight in seq_weights.items():
        if weight > MAX_UINT32:
            raise OverflowError(
                f"Sequence weight ({weight}) exceeds array('I') max ({MAX_UINT32})."
            )
        total_nodes += len(seq_tuple)
        if total_nodes > MAX_INT32:
            raise OverflowError(
                f"Total unique-sequence nodes ({total_nodes}) exceed "
                f"signed 32-bit array('i') max ({MAX_INT32})."
            )

    if total_nodes == 0:
        return vocab, []

    # Compact flat node buffers (fixed size N = total_nodes).
    vals = array("I", [0]) * total_nodes
    node_weight = array("I", [0]) * total_nodes
    prev_idx = array("i", [-1]) * total_nodes
    next_idx = array("i", [-1]) * total_nodes
    alive = bytearray(b"\x01") * total_nodes

    # Intrusive per-pair doubly linked list links (fixed size N, sentinel -1).
    pair_prev = array("i", [-1]) * total_nodes
    pair_next = array("i", [-1]) * total_nodes

    pair_counts: Counter = Counter()
    pair_head: Dict[Tuple[int, int], int] = {}

    # Populate node arrays and intrusive pair DLLs.
    cursor = 0
    for seq_tuple, weight in seq_weights.items():
        seq_len = len(seq_tuple)
        base = cursor
        for offset, token_id in enumerate(seq_tuple):
            if token_id < 0 or token_id > MAX_UINT32:
                raise OverflowError(
                    f"Token ID ({token_id}) out of array('I') range [0, {MAX_UINT32}]."
                )
            idx = base + offset
            vals[idx] = token_id
            node_weight[idx] = weight
            if offset > 0:
                prev_idx[idx] = idx - 1
            if offset < seq_len - 1:
                next_idx[idx] = idx + 1

        for offset in range(seq_len - 1):
            idx = base + offset
            pair = (seq_tuple[offset], seq_tuple[offset + 1])
            pair_counts[pair] += weight
            head = pair_head.get(pair, -1)
            pair_next[idx] = head
            if head != -1:
                pair_prev[head] = idx
            pair_head[pair] = idx

        cursor += seq_len

    # Release duplicate-sequence dictionary immediately to reclaim memory.
    seq_weights.clear()
    del seq_weights

    # Max-heap via (-count, pair) so highest count and lexicographically
    # smallest pair on ties is always at the top.
    heap: List[Tuple[int, Tuple[int, int]]] = [
        (-count, pair) for pair, count in pair_counts.items() if count > 0
    ]
    heapq.heapify(heap)

    merges: List[Tuple[int, int]] = []

    progress = tqdm(
        total=target_vocab_size - len(vocab),
        desc="Training BPE",
        disable=not show_progress,
    )

    def _unlink_pair(
        pair: Tuple[int, int],
        pos: int,
        weight: int,
        dirty: Set[Tuple[int, int]],
    ) -> None:
        p = pair_prev[pos]
        n = pair_next[pos]
        if p != -1:
            pair_next[p] = n
        elif pair_head.get(pair) == pos:
            if n != -1:
                pair_head[pair] = n
            else:
                pair_head.pop(pair, None)
        if n != -1:
            pair_prev[n] = p
        pair_prev[pos] = -1
        pair_next[pos] = -1

        new_count = pair_counts[pair] - weight
        if new_count <= 0:
            pair_counts.pop(pair, None)
            pair_head.pop(pair, None)
        else:
            pair_counts[pair] = new_count
            dirty.add(pair)

    def _link_pair(
        pair: Tuple[int, int],
        pos: int,
        weight: int,
        dirty: Set[Tuple[int, int]],
    ) -> None:
        head = pair_head.get(pair, -1)
        pair_prev[pos] = -1
        pair_next[pos] = head
        if head != -1:
            pair_prev[head] = pos
        pair_head[pair] = pos

        new_count = pair_counts.get(pair, 0) + weight
        pair_counts[pair] = new_count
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

            # Detach all live occurrences of best_pair from its DLL and sort
            # in ascending node-index order to preserve exact left-to-right
            # non-overlapping merge semantics.
            positions: List[int] = []
            cur = pair_head.pop(best_pair, -1)
            while cur != -1:
                nxt = pair_next[cur]
                pair_prev[cur] = -1
                pair_next[cur] = -1
                positions.append(cur)
                cur = nxt
            positions.sort()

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

                # Unlink affected neighboring pairs (best_pair is already detached)
                if l != -1 and alive[l]:
                    _unlink_pair((vals[l], left_id), l, w, dirty_pairs)
                if rr != -1 and alive[rr]:
                    right_pair = (right_id, vals[rr])
                    if right_pair != best_pair:
                        _unlink_pair(right_pair, r, w, dirty_pairs)

                # Merge nodes i and r into node i
                vals[i] = new_token_id
                alive[r] = 0
                next_idx[i] = rr
                if rr != -1:
                    prev_idx[rr] = i

                # Link newly created neighboring pairs
                if l != -1 and alive[l]:
                    _link_pair((vals[l], new_token_id), l, w, dirty_pairs)
                if rr != -1 and alive[rr]:
                    _link_pair((new_token_id, vals[rr]), i, w, dirty_pairs)

            # Remove best_pair and push each modified pair once to the heap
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
    Fast BPE encoding using a min-heap and linked-list structure.

    Preserves the exact merge order and left-to-right behavior
    of the original sequential implementation.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text:
        return []

    sequence = bytes_to_ids(text_to_bytes(text))

    if not merges or len(sequence) < 2:
        return sequence

    if merge_ranks is None:
        merge_ranks = {
            pair: rank for rank, pair in enumerate(merges)
        }

    n = len(sequence)

    # Linked-list arrays.
    values = array("I", sequence)
    prev_idx = array("i", range(-1, n - 1))
    next_idx = array("i", range(1, n + 1))
    next_idx[n - 1] = -1

    alive = bytearray([1]) * n
    versions = array("I", [0]) * n

    # Heap entries: (merge rank, position, version).
    heap = []

    def add_candidate(left: int) -> None:
        if left < 0 or not alive[left]:
            return

        right = next_idx[left]

        if right < 0 or not alive[right]:
            return

        pair = (values[left], values[right])
        rank = merge_ranks.get(pair)

        if rank is not None:
            heapq.heappush(
                heap,
                (rank, left, versions[left]),
            )

    # Initialize all adjacent pairs.
    for i in range(n - 1):
        add_candidate(i)

    while heap:
        rank, left, version = heapq.heappop(heap)

        # Ignore stale heap entries.
        if not alive[left] or versions[left] != version:
            continue

        right = next_idx[left]

        if right < 0 or not alive[right]:
            continue

        pair = (values[left], values[right])

        if merge_ranks.get(pair) != rank:
            continue

        # The selected pair is merged at this position.
        values[left] = INITIAL_VOCAB_SIZE + rank

        # Remove the right node.
        after = next_idx[right]
        next_idx[left] = after

        if after >= 0:
            prev_idx[after] = left

        alive[right] = 0
        versions[left] += 1

        # Invalidate neighboring candidates.
        before = prev_idx[left]

        if before >= 0:
            versions[before] += 1
            add_candidate(before)

        add_candidate(left)

    # Reconstruct the final sequence.
    result = []
    current = 0

    while current >= 0:
        if alive[current]:
            result.append(values[current])
        current = next_idx[current]

    return result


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
