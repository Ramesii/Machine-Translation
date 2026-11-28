"""Evaluate Chinese-to-English or English-to-Chinese translation on a mixed-corpus split."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sacrebleu.metrics import BLEU, CHRF

from evaluation_report import append_evaluation_row, checkpoint_name
from project_paths import DATA_DIR, PROJECT_ROOT, checksum, load_mixed_manifest
from translate import Translator, add_inference_options


def evaluate(args, translator=None, *, model_name=None, model_id=None):
    """Evaluate a local checkpoint or a supplied translation adapter on the same splits and metrics."""
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    data_dir = args.data_dir
    path = data_dir / f"{args.split}.jsonl"
    manifest = load_mixed_manifest(data_dir)
    split_hash = checksum(path)
    if split_hash != manifest["splits"][args.split]["sha256"]:
        raise ValueError(f"{path} differs from the split recorded in its manifest.json.")
    local = translator is None
    if local:
        translator = Translator(args.checkpoint, args.device)
        checkpoint = args.checkpoint.resolve()
        if checkpoint.is_relative_to(PROJECT_ROOT):
            checkpoint = checkpoint.relative_to(PROJECT_ROOT)
        model_id = f"{checkpoint} ({translator.checkpoint_sha256[:12]})"
        model_name = model_name or getattr(args, "model_name", None) or checkpoint_name(args.checkpoint)
    elif not (args.output_dir and model_name and model_id):
        raise ValueError("An external model requires an output directory, model name and model ID.")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows:
        raise ValueError(f"Empty split: {path}")
    indices = range(len(rows))
    if args.limit is not None and args.limit < len(rows):
        indices = sorted(random.Random(args.seed).sample(indices, args.limit))
    source_lang, target_lang = args.direction.split("-")
    source_field, reference_field = ("src", "tgt") if source_lang == "en" else ("tgt", "src")
    sources = [rows[i][source_field] for i in indices]
    references = [rows[i][reference_field] for i in indices]
    hypotheses = translator.translate(sources, args.batch_size, args.beam_size, args.direction)
    metrics = {"BLEU": BLEU(tokenize="zh" if target_lang == "zh" else "13a"), "chrF2": CHRF(beta=2)}

    def scores(hyps, refs):
        values = {name: metric.corpus_score(hyps, [refs]).score for name, metric in metrics.items()}
        values["EM"] = 100 * sum(h == r for h, r in zip(hyps, refs, strict=True)) / len(refs)
        return values

    result = {
        "direction": args.direction,
        "data_dir": str(data_dir),
        "dataset": manifest.get("dataset"),
        "config": manifest.get("config"),
        "revision": manifest.get("revision"),
        "split": args.split,
        "split_sha256": split_hash,
        "model_name": model_name,
        "model_id": model_id,
        "checkpoint_sha256": getattr(translator, "checkpoint_sha256", None),
        "sentences": len(indices),
        "subset_seed": args.seed if len(indices) < len(rows) else None,
        "checkpoint_epoch": getattr(translator, "epoch", None),
        "beam_size": args.beam_size,
        "device": str(translator.device),
        "model": scores(hypotheses, references),
        "copy_source": scores(sources, references),
        "signature": {name: str(metric.get_signature()) for name, metric in metrics.items()},
        "by_source_length": {},
    }
    if not local:
        result["model_metadata"] = getattr(translator, "evaluation_metadata", {})
    corpora = {}
    for j, i in enumerate(indices):
        if "corpus" in rows[i]:
            corpora.setdefault(rows[i]["corpus"], []).append(j)
    if corpora:
        result["by_corpus"] = {
            name: {"sentences": len(group), **scores([hypotheses[j] for j in group], [references[j] for j in group])}
            for name, group in corpora.items()
        }
    if source_lang == "zh":
        lengths = [len("".join(text.split())) for text in sources]
        result["source_length_unit"] = "non-whitespace characters"
        cut1, cut2 = 20, 40
    else:
        lengths = [len(text.split()) for text in sources]
        result["source_length_unit"] = "whitespace-delimited words"
        cut1, cut2 = 10, 25
    for lower, upper in [(1, cut1), (cut1 + 1, cut2), (cut2 + 1, None)]:
        label = f"{lower}+" if upper is None else f"{lower}-{upper}"
        group = [i for i, length in enumerate(lengths) if length >= lower and (upper is None or length <= upper)]
        if group:
            result["by_source_length"][label] = {
                "sentences": len(group),
                **scores([hypotheses[i] for i in group], [references[i] for i in group]),
            }
    output_root = args.output_dir or args.checkpoint.parent
    if args.output_dir is None:
        trained_hash = translator.training_corpus.get("splits", {}).get(args.split, {}).get("sha256")
        if trained_hash != split_hash:
            # A baseline can have different training data but uses the same mixed test.
            suffix = "mixed" if data_dir.resolve() == DATA_DIR else f"{data_dir.name}-{split_hash[:12]}"
            output_root = output_root / f"eval-{suffix}"
    output = output_root / args.direction / f"{args.split}-beam{args.beam_size}"
    if len(indices) < len(rows):
        output = output.with_name(f"{output.name}-n{len(indices)}-seed{args.seed}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        with (stage / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for i, src, ref, pred in zip(indices, sources, references, hypotheses, strict=True):
                record = {"line": i + 1, "direction": args.direction, "src": src, "tgt": ref, "prediction": pred}
                if "corpus" in rows[i]:
                    record["corpus"] = rows[i]["corpus"]
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        (stage / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for name in ("predictions.jsonl", "metrics.json"):
            (stage / name).replace(output / name)
    report = append_evaluation_row(result)
    print(json.dumps(result, indent=2))
    print(f"Saved evaluation to {output}")
    print(f"Saved result table to {report}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_options(parser)
    parser.add_argument("--model-name", help="Display name in the comparison table")
    parser.set_defaults(beam_size=3)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Prepared mixed English/Chinese corpus")
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, help="Parent of direction-specific result directories")
    parser.add_argument("--limit", type=int, help="Score a seeded random subset of this split")
    parser.add_argument("--seed", type=int, default=42)
    torch.set_num_threads(4)
    evaluate(parser.parse_args())
