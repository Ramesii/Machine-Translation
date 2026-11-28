"""Read sampled training pairs and track the English words in their source text."""

import hashlib
import json
import random
import re
import zlib
from pathlib import Path


ENGLISH_WORD = re.compile(r"(?<!\w)[A-Za-z]+(?:['’][A-Za-z]+)*(?!\w)")


def normalize_english_word(word: str) -> str:
    return word.lower().replace("’", "'")


def iter_parallel_pairs(path, limit, seed, split_info=None):
    """Stream the seeded subset in file order and verify the complete split on exhaustion."""
    info = split_info or {}
    expected_count = info.get("pairs")
    expected_hash = info.get("sha256")
    digest = hashlib.sha256() if expected_hash else None
    with path.open("rb") as stream:
        selected = None
        if limit is not None:
            count = expected_count
            if count is None:
                count = sum(1 for _ in stream)
                stream.seek(0)
            if limit < count:
                selected = set(random.Random(seed).sample(range(count), limit))
        line_count = 0
        for line_count, line in enumerate(stream, 1):
            if digest is not None:
                digest.update(line)
            if selected is not None and line_count - 1 not in selected:
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in ("src", "tgt")
            ):
                raise ValueError(f"{path}:{line_count}: expected nonempty src and tgt strings")
            yield row["src"], row["tgt"]
    if expected_count is not None and line_count != expected_count:
        raise ValueError(f"{path}: found {line_count} pairs, expected {expected_count} from manifest.json")
    if digest is not None and digest.hexdigest() != expected_hash:
        raise ValueError(f"{path}: SHA-256 differs from recorded split")
    if not line_count or (selected is not None and not selected):
        raise ValueError(f"Empty split: {path}")


def english_words_from_pairs(pairs, *, expected_size=None) -> frozenset[str]:
    words = set()
    count = 0
    for count, (english, _) in enumerate(pairs, 1):
        words.update(normalize_english_word(m[0]) for m in ENGLISH_WORD.finditer(english))
    if expected_size is not None and count != expected_size:
        raise ValueError("Selected pair count differs from the training checkpoint.")
    return frozenset(words)


def pack_training_words(pairs) -> bytes:
    words = english_words_from_pairs(pairs)
    return zlib.compress("\n".join(sorted(words)).encode("ascii"))


def load_training_words(packed, checkpoint, args, corpus, train_size) -> frozenset[str] | None:
    """Use the embedded vocabulary or rebuild from the original, hash-verified split."""
    if isinstance(packed, bytes):
        try:
            return frozenset(zlib.decompress(packed).decode("ascii").splitlines())
        except (zlib.error, UnicodeDecodeError):
            pass
    train_info = corpus.get("splits", {}).get("train", {})
    if (not train_info.get("sha256") or corpus.get("source_language") != "en" or
            "train_limit" not in args or not isinstance(train_size, int) or train_size < 1):
        return None
    limit, seed = args["train_limit"], args.get("seed")
    if limit is not None and (not isinstance(limit, int) or limit < 1 or not isinstance(seed, int)):
        return None
    roots = []
    if stored := corpus.get("data_dir_from_checkpoint"):
        roots.append(checkpoint.parent / stored)
    if stored := args.get("data_dir"):
        directory = Path(stored)
        roots.extend([directory, Path(__file__).resolve().parent / directory])
    for root in dict.fromkeys(p.resolve() for p in roots):
        try:
            pairs = iter_parallel_pairs(root / "train.jsonl", limit, seed, train_info)
            return english_words_from_pairs(pairs, expected_size=train_size)
        except (OSError, ValueError):
            continue
    return None
