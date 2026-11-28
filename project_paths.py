"""Locations and manifest shared by the mixed-corpus training and evaluation tools."""

import hashlib
import json
import re
from datetime import datetime
from itertools import count
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "mixed-en-zh"
RUN_DIR = PROJECT_ROOT / "runs" / "mixed-zh-en"
_RUN_NAME = re.compile(r"(?P<base>.+)-(?P<timestamp>\d{8}-\d{6})(?:-(?P<serial>\d+))?")
RUN_COMPLETE = ".completed"


def create_run_dir(parent: Path) -> Path:
    """Reserve a fresh directory once per training invocation, including concurrent starts."""
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for serial in count(1):
        suffix = "" if serial == 1 else f"-{serial}"
        directory = parent / f"{RUN_DIR.name}-{timestamp}{suffix}"
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory


def run_base_name(directory_name: str) -> str:
    match = _RUN_NAME.fullmatch(directory_name)
    return match["base"] if match else directory_name


def default_checkpoint() -> Path:
    """Find the newest completed default run, falling back to the original checkpoint."""
    candidates = []
    for directory in RUN_DIR.parent.glob(f"{RUN_DIR.name}-*"):
        match = _RUN_NAME.fullmatch(directory.name)
        if match and match["base"] == RUN_DIR.name:
            checkpoint = directory / "best.pt"
            if (directory / RUN_COMPLETE).is_file() and checkpoint.is_file():
                candidates.append((match["timestamp"], int(match["serial"] or 1), checkpoint))
    return max(candidates)[2] if candidates else RUN_DIR / "best.pt"


# Keep a path for callers that previously imported this constant.
DEFAULT_CHECKPOINT = default_checkpoint()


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
