"""Prepare parallel English/Chinese sentences from the IWSLT 2017 TED archive."""

import json
from itertools import chain
from xml.etree import ElementTree
from zipfile import ZipFile

from corpora import download_archive, write_source_manifest
from project_paths import checksum


REVISION = "c18a4f81a47ae6fa079fe9d32db288ddde38451d"
REPO = "https://huggingface.co/datasets/IWSLT/iwslt2017"
ARCHIVE_PATH = "data/2017-01-trnted/texts/en/zh/en-zh.zip"
URL = f"{REPO}/resolve/{REVISION}/{ARCHIVE_PATH}"
ARCHIVE_SHA256 = "33bec34a7234b5fb5faf09977b19569072c454a4fe79f5e7210d04b3d0e3184f"
EXPECTED_COUNTS = {"train": 231266, "valid": 879, "test": 8549}
TEST_SETS = [f"tst{year}" for year in range(2010, 2016)]


def training_pairs(archive):
    with (
        archive.open("en-zh/train.tags.en-zh.en") as english,
        archive.open("en-zh/train.tags.en-zh.zh") as chinese,
    ):
        for en, zh in zip(english, chinese, strict=True):
            src, tgt = en.decode("utf-8").strip(), zh.decode("utf-8").strip()
            if src.startswith("<") != tgt.startswith("<"):
                raise ValueError("Misaligned training metadata")
            if src.startswith("<doc ") and src != tgt:
                raise ValueError("Misaligned training document IDs")
            if not src.startswith("<"):
                yield src, tgt


def xml_segments(archive, name, lang):
    path = f"en-zh/IWSLT17.TED.{name}.en-zh.{lang}.xml"
    for doc in ElementTree.fromstring(archive.read(path)).iter("doc"):
        for seg in doc.iter("seg"):
            yield (doc.attrib["docid"], seg.attrib["id"]), "".join(seg.itertext()).strip()


def evaluation_pairs(archive, name):
    english = xml_segments(archive, name, "en")
    chinese = xml_segments(archive, name, "zh")
    for (src_id, src), (tgt_id, tgt) in zip(english, chinese, strict=True):
        if src_id != tgt_id:
            raise ValueError(f"Misaligned segment {name} {src_id} / {tgt_id}")
        yield src, tgt


def prepare(output, archive):
    output.mkdir()
    if archive is None:
        archive = output / "en-zh.zip"
        download_archive(URL, archive)
    if checksum(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive SHA-256 mismatch. Download the pinned archive again.")
    manifest = {
        "dataset": "IWSLT/iwslt2017",
        "config": "iwslt2017-en-zh",
        "source_language": "en",
        "target_language": "zh",
        "revision": REVISION,
        "archive_url": URL,
        "archive_sha256": ARCHIVE_SHA256,
        "license": "CC BY-NC-ND 4.0 (see dataset card)",
        "splits": {},
    }
    with ZipFile(archive) as corpus:
        splits = {
            "train": (["train.tags"], training_pairs(corpus)),
            "valid": (["dev2010"], evaluation_pairs(corpus, "dev2010")),
            "test": (TEST_SETS, chain.from_iterable(evaluation_pairs(corpus, name) for name in TEST_SETS)),
        }
        for split, (parts, pairs) in splits.items():
            path = output / f"{split}.jsonl"
            count = 0
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for src, tgt in pairs:
                    if not src or not tgt:
                        raise ValueError(f"Empty segment in {split} at row {count + 1}")
                    stream.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
                    count += 1
            if count != EXPECTED_COUNTS[split]:
                raise ValueError(f"Unexpected count for {split}: {count}")
            manifest["splits"][split] = {"parts": parts, "pairs": count, "sha256": checksum(path)}
            print(f"{split}: {count:,} pairs")
    write_source_manifest(output, manifest)
