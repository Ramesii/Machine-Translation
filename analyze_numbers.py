"""Count how often a translation retains numeric values shared by its source and human reference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from project_paths import DATA_DIR, checksum


NUMBER = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?")


def numeric_forms(text):
    normalized = unicodedata.normalize("NFKC", text)
    return {match.group().replace(",", "") for match in NUMBER.finditer(normalized)}


def count_preserved(predictions, test_rows, test_hash):
    info = json.loads(predictions.with_name("metrics.json").read_text(encoding="utf-8"))
    if info["split_sha256"] != test_hash or info["sentences"] != len(test_rows):
        raise ValueError(f"{predictions}: expected predictions for this complete test split")
    direction = info["direction"]
    src, ref = ("src", "tgt") if direction == "en-zh" else ("tgt", "src")
    eligible, preserved = Counter(), Counter()
    with predictions.open(encoding="utf-8") as stream:
        for line, (encoded, row) in enumerate(zip(stream, test_rows, strict=True), 1):
            pred = json.loads(encoded)
            if (pred["line"], pred["direction"], pred["src"], pred["tgt"]) != (line, direction, row[src], row[ref]):
                raise ValueError(f"{predictions}:{line}: prediction and test split do not align")
            shared = numeric_forms(row[src]) & numeric_forms(row[ref])
            matched = shared & numeric_forms(pred["prediction"])
            eligible[row["corpus"]] += len(shared)
            preserved[row["corpus"]] += len(matched)
    for domain in ["overall", *sorted(eligible)]:
        total = sum(eligible.values()) if domain == "overall" else eligible[domain]
        kept = sum(preserved.values()) if domain == "overall" else preserved[domain]
        percent = f"{100 * kept / total:.2f}%" if total else "n/a"
        print(f"{direction}  {domain:20}  {kept}/{total}  {percent}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path, help="One or more complete predictions.jsonl files")
    parser.add_argument("--test-file", type=Path, default=DATA_DIR / "test.jsonl")
    args = parser.parse_args()
    split_hash = checksum(args.test_file)
    with args.test_file.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for path in args.predictions:
        print(path)
        count_preserved(path, rows, split_hash)
