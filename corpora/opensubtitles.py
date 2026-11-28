"""Create a movie-disjoint English–Simplified Chinese benchmark from OPUS v2016."""

import hashlib
import html
import json
import random
import re
import sqlite3
import unicodedata
from functools import lru_cache
from importlib.metadata import version
from zipfile import ZipFile

from corpora import download_archive, write_source_manifest
from project_paths import checksum


URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2016/moses/en-zh.txt.zip"
ARCHIVE_SHA256 = "65e636ae74af4954b10a64840f98a94a606676e22abc42700180cb2b424d2f25"
RAW_ROWS = 9_304_777
PREFIX = "OpenSubtitles.en-zh."
SEED = 5489
HELDOUT = 2000
TRAIN_PAIRS = 120_000
PREPARATION_VERSION = 1
MAX_RANDOM = 2**63
HAN = re.compile(r"[\u3400-\u9fff]")
NON_CHINESE_SCRIPT = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")
TAGS = re.compile(r"<[^<>]{1,120}>|\{\\[^}]{1,120}\}")
NOISE = re.compile(r"https?://|www\.|opensubtitles|字幕组|字幕組|subtitles? by", re.I)


def clean(text):
    text = html.unescape(text.decode("utf-8")).strip("\ufeff")
    return " ".join(TAGS.sub("", unicodedata.normalize("NFC", text)).split()).strip()


def matching_key(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


@lru_cache(maxsize=32768)
def movie_split(movie):
    digest = hashlib.sha256(f"{SEED}/{movie}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return "valid" if bucket < 5 else "test" if bucket < 10 else "train"


def aligned_movie(ids):
    en, zh, *_ = ids.split(b"\t")
    # OPUS .ids uses lang/year/IMDb/subtitle.xml.gz on both sides.
    a, b = en.split(b"/")[-2], zh.split(b"/")[-2]
    if a.isdigit() and a == b:
        return a.decode("ascii").lstrip("0") or "0"
    return None


def usable_pair(src, tgt):
    if not (1 <= len(src) <= 240 and 1 <= len(tgt) <= 120):
        return False
    words = re.findall(r"[a-zA-Z]+", src)
    chars = len(HAN.findall(tgt))
    if not words or not chars or HAN.search(src) or NON_CHINESE_SCRIPT.search(tgt):
        return False
    if "\ufffd" in src + tgt or NOISE.search(src) or NOISE.search(tgt):
        return False
    # Remove bilingual overlays and severe length mismatches while retaining short greetings.
    target_words = re.findall(r"[a-z]+", tgt.lower())
    source_words = " " + " ".join(w.lower() for w in words) + " "
    if source_words in (" " + " ".join(target_words) + " "):
        return False
    return (sum(map(len, target_words)) <= max(6, chars)
            and chars <= 8 * len(words) + 8 and len(words) <= 3 * chars + 3)


def index_candidates(archive, db, converter, train_size):
    # Rank every physical row by a seeded random number. Only promising ranks need
    # decoding and disk storage. Held-out thresholds do not depend on train_size.
    rates = {"train": 0.90, "valid": 0.05, "test": 0.05}
    cutoffs = {
        split: min(MAX_RANDOM, int(3 * size / (rate * RAW_ROWS) * MAX_RANDOM))
        for (split, rate), size in zip(rates.items(), (max(20_000, train_size), HELDOUT, HELDOUT), strict=True)
    }
    largest = max(cutoffs.values())
    numbers = random.Random(SEED)
    db.execute("CREATE TABLE candidate (split TEXT, rank INTEGER, line INTEGER, movie TEXT, src TEXT, tgt TEXT)")
    count = 0
    with (ZipFile(archive) as corpus, corpus.open(PREFIX + "en") as english,
          corpus.open(PREFIX + "zh") as chinese, corpus.open(PREFIX + "ids") as ids):
        for count, (src, tgt, metadata) in enumerate(zip(english, chinese, ids, strict=True), 1):
            rank = numbers.getrandbits(63)
            if rank >= largest:
                continue
            movie = aligned_movie(metadata)
            if movie is None:
                continue
            split = movie_split(movie)
            if rank >= cutoffs[split]:
                continue
            src, tgt = clean(src), clean(tgt)
            if usable_pair(src, tgt):
                db.execute("INSERT INTO candidate VALUES (?, ?, ?, ?, ?, ?)",
                           (split, rank, count, movie, src, converter.convert(tgt)))
    if count != RAW_ROWS:
        raise ValueError(f"Unexpected row count: {count:,}.")
    db.execute("CREATE INDEX priority ON candidate(split, rank)")


def write_splits(stage, db, train_size):
    reserved_en, reserved_zh = set(), set()
    # Common dialogue belongs in the learning data. Give a fixed train-only sample
    # first claim on its utterances before selecting the two evaluation sets.
    common_en, common_zh = set(), set()
    for src, tgt in db.execute("SELECT src,tgt FROM candidate WHERE split='train' ORDER BY rank,line LIMIT 20000"):
        common_en.add(matching_key(src))
        common_zh.add(matching_key(tgt))
    details = {}
    for split, limit in (("test", HELDOUT), ("valid", HELDOUT), ("train", train_size)):
        path = stage / f"{split}.jsonl"
        count = 0
        movies = set()
        # Store selected pair identities on disk so a larger training cap remains usable.
        db.execute("CREATE TEMP TABLE selected (en TEXT, zh TEXT, PRIMARY KEY(en, zh)) WITHOUT ROWID")
        with path.open("w", encoding="utf-8", newline="\n") as output:
            rows = db.execute("SELECT line, movie, src, tgt FROM candidate WHERE split=? ORDER BY rank, line", (split,))
            for line, movie, src, tgt in rows:
                en, zh = matching_key(src), matching_key(tgt)
                if en in reserved_en or zh in reserved_zh:
                    continue
                if split != "train" and (en in common_en or zh in common_zh):
                    continue
                inserted = db.execute("INSERT OR IGNORE INTO selected VALUES (?, ?)", (en, zh))
                if not inserted.rowcount:
                    continue
                output.write(json.dumps({"src": src, "tgt": tgt, "movie_id": movie, "opus_line": line},
                                        ensure_ascii=False) + "\n")
                movies.add(movie)
                count += 1
                if count == limit:
                    break
            rows.close()
        if count != limit:
            raise ValueError(f"Only {count:,} clean {split} rows available for cap {limit:,}.")
        if split != "train":
            for en, zh in db.execute("SELECT en, zh FROM selected"):
                reserved_en.add(en)
                reserved_zh.add(zh)
        db.execute("DROP TABLE selected")
        details[split] = {"pairs": count, "movies": len(movies), "sha256": checksum(path)}
        print(f"{split}: {count:,} pairs from {len(movies):,} movies", flush=True)
    return details


def prepare(output, archive):
    from opencc import OpenCC

    if version("OpenCC") != "1.1.9":
        raise ValueError("Install OpenCC==1.1.9 for this reproducible preparation.")
    output.mkdir()
    if archive is None:
        archive = output / "en-zh.txt.zip"
        download_archive(URL, archive)
    if checksum(archive) != ARCHIVE_SHA256:
        raise ValueError("OPUS v2016 archive SHA-256 mismatch.")
    print("Sampling aligned subtitles across all 9,304,777 rows...", flush=True)
    db = sqlite3.connect(output / "sampling.sqlite")
    try:
        index_candidates(archive, db, OpenCC("t2s"), TRAIN_PAIRS)
        details = write_splits(output, db, TRAIN_PAIRS)
    finally:
        db.close()
    manifest = {
        "dataset": "OPUS/OpenSubtitles", "config": "en-zh", "revision": "v2016",
        "source_language": "en", "target_language": "zh", "archive_url": URL,
        "archive_sha256": ARCHIVE_SHA256, "raw_alignment_rows": RAW_ROWS,
        "publication": "https://aclanthology.org/L16-1147/",
        "source": "https://www.opensubtitles.org/",
        "chinese_normalization": "OpenCC 1.1.9 t2s, applied to the OPUS zh column",
        "preparation_version": PREPARATION_VERSION,
        "sampling_seed": SEED,
        "split_method": "Hash IMDb movie ID with seed into 90/5/5 train/valid/test buckets. "
                        "Select clean rows by fixed random rank within each bucket. These are project splits.",
        "deduplication": "NFKC casefold, keep letters and digits. Keep one normalized pair per split. "
                         "Reserve both sides of the first 20,000 ranked training-movie candidates for "
                         "training. Select test then validation, excluding either side from later splits.",
        "splits": details,
    }
    write_source_manifest(output, manifest)
