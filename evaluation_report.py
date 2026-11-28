"""Keep comparable translation results together in the working directory's UTF-8 text table."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir

from project_paths import run_base_name


COLUMNS = ("Model", "Direction", "BLEU", "chrF2", "EM (%)", "Copy BLEU", "Copy chrF2")
WEIGHTS = "Weights by row (checkpoint digest or pinned model revision)"
CHECKPOINT_NAMES = {
    "mixed-zh-en": "Transformer (mixed)",
}


def checkpoint_name(checkpoint):
    path = Path(str(checkpoint).replace("\\", "/"))
    if path.name == "best.pt":
        base = run_base_name(path.parent.name)
        return CHECKPOINT_NAMES.get(base, base or path.stem)
    return path.stem


def _group(dataset, split, count, beam, seed, digest):
    return (f"Dataset={dataset} | Split={split} | Sentences={count} | Beam={beam}"
            f" | Sample seed={seed if seed is not None else '-'} | Split SHA-256={digest}")


def _read_table(text):
    groups = {}
    if not text.strip():
        return groups
    for section in text.strip().split("\n\n"):
        group, header, *body = section.splitlines()
        if not group.startswith("Dataset=") or tuple(c.strip() for c in header.split("|")) != COLUMNS:
            raise ValueError("Unrecognized evaluation_results.txt format; existing results were preserved.")
        boundary = body.index(WEIGHTS)
        records = []
        for line, ref in zip(body[:boundary], body[boundary + 1:], strict=True):
            row = tuple(c.strip() for c in line.split("|"))
            if len(row) != len(COLUMNS) or not ref.startswith("  "):
                raise ValueError("Invalid evaluation_results.txt row; existing results were preserved.")
            records.append((row, ref.strip()))
        groups[group] = records
    return groups


def _render(groups):
    sections = []
    # Keep complete test runs above subsets and validation runs.
    for group in sorted(groups, key=lambda g: (" | Split=test | " not in g, " | Sample seed=- | " not in g, g)):
        records = sorted(groups[group], key=lambda rec: (rec[0][0].casefold(), rec[0][1] != "zh-en", rec[1]))
        rows = [COLUMNS, *(row for row, _ in records)]
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        table = [" | ".join(cell.ljust(widths[i]) if i < 2 else cell.rjust(widths[i])
                            for i, cell in enumerate(row)) for row in rows]
        sections.append("\n".join([group, *table, WEIGHTS, *("  " + ref for _, ref in records)]))
    return "\n\n".join(sections) + "\n"


@contextmanager
def _report_lock(path):
    # Use a stable lock separate from the atomic replacement of the report itself.
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path.resolve())))).hexdigest()
    with (Path(gettempdir()) / f"mt-evaluation-{key}.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def append_evaluation_row(result, checkpoint=None):
    """Update the row for identical weights and protocol; preserve distinct experiments."""
    report = Path.cwd() / "evaluation_results.txt"
    name = result.get("model_name") or checkpoint_name(checkpoint)
    name = " ".join(name.split()).replace("|", "/")
    ref = result.get("model_id") or f"{checkpoint} ({result['checkpoint_sha256'][:12]})"
    ref = " ".join(str(ref).splitlines())
    group = _group(result.get("dataset") or result["data_dir"], result["split"], result["sentences"],
                   result["beam_size"], result["subset_seed"], result["split_sha256"])
    model, baseline = result["model"], result["copy_source"]
    em = f"{model['EM']:.2f}" if "EM" in model else "-"
    row = (name, result["direction"], f"{model['BLEU']:.2f}", f"{model['chrF2']:.2f}", em,
           f"{baseline['BLEU']:.2f}", f"{baseline['chrF2']:.2f}")
    with _report_lock(report):
        groups = _read_table(report.read_text(encoding="utf-8-sig")) if report.exists() else {}
        records = groups.setdefault(group, [])
        records[:] = [(r, w) for r, w in records if not (r[:2] == row[:2] and w == ref)]
        records.append((row, ref))
        tmp = None
        try:
            with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=report.parent, delete=False) as stream:
                tmp = Path(stream.name)
                stream.write(_render(groups))
            tmp.replace(report)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
    return report
