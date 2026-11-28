"""Locations and manifest shared by the mixed-corpus training and evaluation tools."""

import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "mixed-en-zh"
RUN_DIR = PROJECT_ROOT / "runs" / "mixed-zh-en"
DEFAULT_CHECKPOINT = RUN_DIR / "best.pt"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mixed_manifest(data_dir):
    path = data_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run prepare_data.py to prepare the mixed corpus.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("source_language"), manifest.get("target_language")) != ("en", "zh"):
        raise ValueError(f"{path}: expected English src and Chinese tgt.")
    sources = manifest.get("sources")
    if not isinstance(sources, dict) or len(sources) < 2:
        raise ValueError(f"{path}: expected a mixed corpus with at least two sources. Run prepare_data.py.")
    return manifest
