"""Prepare the mixed English–Chinese dataset from IWSLT 2017 and OpenSubtitles2016."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from corpora import iwslt, opensubtitles
from project_paths import DATA_DIR, checksum


DATASET = "IWSLT2017+OpenSubtitles2016"
REVISION = "mixed-v1"
SPLITS = ("test", "valid", "train")
MANIFEST_SHA256 = "a4d39c52884496a067d1c6fea5ce77a339efd04e9bbfbe6f99915a5055698ae6"


def input_manifest(directory, dataset, config):
    path = directory / "manifest.json"
    info = json.loads(path.read_text(encoding="utf-8-sig"))
    if (info.get("dataset"), info.get("config")) != (dataset, config):
        raise ValueError(f"{path}: expected dataset {dataset} and configuration {config}.")
    if (info.get("source_language"), info.get("target_language")) != ("en", "zh"):
        raise ValueError(f"{path}: expected English src and Chinese tgt.")
    return {
        "dataset": dataset, "config": config, "revision": info["revision"],
        "manifest_sha256": checksum(path),
        "splits": {split: {k: info["splits"][split][k] for k in ("pairs", "sha256")}
                   for split in SPLITS},
    }


def read_rows(path, expected):
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for count, line in enumerate(stream, 1):
            digest.update(line)
            row = json.loads(line.decode("utf-8-sig" if count == 1 else "utf-8"))
            if (not isinstance(row, dict)
                    or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("src", "tgt"))):
                raise ValueError(f"{path}, row {count}: expected nonempty src and tgt strings.")
            yield count, row
    if count != expected["pairs"] or digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"{path}: row count or SHA-256 differs from the source manifest.")


def combine(stage, sources, directories):
    blocked_en, blocked_zh = set(), set()
    retained_pairs = set()
    splits = {}
    for split in SPLITS:
        reserve_en, reserve_zh = set(), set()
        path = stage / f"{split}.jsonl"
        per_corpus = {}
        with path.open("wb") as output:
            for corpus, directory in directories.items():
                expected = sources[corpus]["splits"][split]
                kept = overlaps = duplicates = 0
                digest = hashlib.sha256()
                for line, row in read_rows(directory / path.name, expected):
                    en = opensubtitles.matching_key(row["src"])
                    zh = opensubtitles.matching_key(row["tgt"])
                    if split != "train":
                        # Also reserve both sides of original validation rows that
                        # are later excluded due to overlap with the test partition.
                        reserve_en.add(en)
                        reserve_zh.add(zh)
                    if en in blocked_en or zh in blocked_zh:
                        overlaps += 1
                        continue
                    if split == "train":
                        pair = (en, zh)
                        if pair in retained_pairs:
                            duplicates += 1
                            continue
                        retained_pairs.add(pair)
                    row["corpus"] = corpus
                    row["source_line"] = line
                    encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                    output.write(encoded)
                    digest.update(encoded)
                    kept += 1
                per_corpus[corpus] = {
                    "pairs": kept, "sha256": digest.hexdigest(),
                    "removed_heldout_overlap": overlaps, "removed_duplicate_pairs": duplicates,
                }
        blocked_en.update(reserve_en)
        blocked_zh.update(reserve_zh)
        count = sum(part["pairs"] for part in per_corpus.values())
        if not count:
            raise ValueError(f"No usable samples in combined split {split}.")
        splits[split] = {"pairs": count, "sha256": checksum(path), "corpora": per_corpus}
        print(f"{split}: {count:,} pairs (" +
              ", ".join(f"{k}: {v['pairs']:,}" for k, v in per_corpus.items()) + ")")
    return splits


def verify(output):
    manifest = output / "manifest.json"
    if not manifest.is_file() or checksum(manifest) != MANIFEST_SHA256:
        raise ValueError(f"{output} does not contain the expected {REVISION} manifest. Choose a new --output directory.")
    splits = json.loads(manifest.read_text(encoding="utf-8"))["splits"]
    for split in SPLITS:
        path = output / f"{split}.jsonl"
        if not path.is_file() or checksum(path) != splits[split]["sha256"]:
            raise ValueError(f"{path} is missing or differs from the manifest. Rebuild in a new --output directory.")


def prepare(output, iwslt_archive=None, opensubtitles_archive=None):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        verify(output)
        print(f"Verified existing mixed dataset at {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary)
        directories = {"iwslt2017": work / "ted", "opensubtitles2016": work / "subtitles"}
        iwslt.prepare(directories["iwslt2017"], iwslt_archive)
        opensubtitles.prepare(directories["opensubtitles2016"], opensubtitles_archive)
        sources = {
            "iwslt2017": input_manifest(directories["iwslt2017"], "IWSLT/iwslt2017", "iwslt2017-en-zh"),
            "opensubtitles2016": input_manifest(directories["opensubtitles2016"], "OPUS/OpenSubtitles", "en-zh"),
        }
        stage = work / "prepared"
        stage.mkdir()
        stats = combine(stage, sources, directories)
        manifest = {
            "dataset": DATASET, "config": "en-zh", "revision": REVISION,
            "source_language": "en", "target_language": "zh",
            "source_order": list(directories), "sources": sources,
            "normalization": "NFKC, casefold, retain letters and digits (same key as OpenSubtitles preparation).",
            "selection": "Keep every original test row. Remove validation rows sharing either normalized "
                         "side with any original test row. Remove training rows sharing either side "
                         "with any original validation or test row, then keep the first occurrence of "
                         "each normalized training pair, in source_order and original line order.",
            "splits": stats,
        }
        (stage / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        verify(stage)
        if output.exists():
            if output.is_dir() and not any(output.iterdir()):
                # An existing empty directory may be a mount point. Keep the directory,
                # create exclusively and publish its manifest after all data files.
                created = []
                try:
                    for name in [*(f"{split}.jsonl" for split in SPLITS), "manifest.json"]:
                        path = output / name
                        with (stage / name).open("rb") as src, path.open("xb") as dest:
                            created.append(path)
                            shutil.copyfileobj(src, dest)
                except BaseException:
                    for path in reversed(created):
                        path.unlink(missing_ok=True)
                    raise
                print(f"Prepared mixed dataset at {output}")
                return
            verify(output)
            print(f"Verified existing mixed dataset at {output}")
            return
        stage.rename(output)
        print(f"Prepared mixed dataset at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR, help="Mixed dataset directory")
    parser.add_argument("--iwslt-archive", type=Path, help="Local copy of the pinned IWSLT en-zh.zip")
    parser.add_argument("--opensubtitles-archive", type=Path, help="Local copy of the pinned OPUS en-zh.txt.zip")
    args = parser.parse_args()
    prepare(args.output, args.iwslt_archive, args.opensubtitles_archive)
