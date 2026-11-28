"""Evaluate the two released OPUS-MT Marian translation models on the mixed split."""

import argparse
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer

from evaluate import evaluate
from project_paths import DATA_DIR, PROJECT_ROOT, checksum


MODELS = {
    "en-zh": ("408d9bc410a388e1d9aef112a2daba955b945255",
              "69a1d6ec829cee349360b3b677ac0aa99a7d88822d1a6578370029efffdca3f5"),
    "zh-en": ("cf109095479db38d6df799875e34039d4938aaa6",
              "9d8ceb91d103ef89400c9d9d62328b4858743cf8924878aee3b8afc594242ce0"),
}
FILES = ("pytorch_model.bin", "config.json", "generation_config.json", "vocab.json",
         "source.spm", "target.spm", "tokenizer_config.json")


class OpusTranslator:
    def __init__(self, direction, device, offline):
        repo_id = f"Helsinki-NLP/opus-mt-{direction}"
        revision, expected_hash = MODELS[direction]
        self.model_id = f"{repo_id}@{revision}"
        folder = Path(snapshot_download(repo_id, revision=revision, allow_patterns=list(FILES),
                                        local_files_only=offline))
        self.checkpoint_sha256 = checksum(folder / "pytorch_model.bin")
        if self.checkpoint_sha256 != expected_hash:
            raise ValueError(f"Unexpected SHA-256 for {self.model_id}.")
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = MarianTokenizer.from_pretrained(folder)
        self.model = MarianMTModel.from_pretrained(folder, dtype=dtype).to(self.device).eval()
        self.direction = direction
        self.tag = ">>cmn_Hans<<" if direction == "en-zh" else ""
        if self.tag and self.tag not in self.tokenizer.supported_language_codes:
            raise ValueError(f"Missing target language token {self.tag} in {self.model_id}")
        self.evaluation_metadata = {
            "source_model": repo_id, "model_revision": revision, "weight_sha256": expected_hash,
            "target_language_tag": self.tag or None, "adaptation": "zero-shot",
            "source_max_tokens": 96, "target_max_tokens": 96, "length_penalty": 0.6,
            "dtype": str(dtype), "transformers_version": transformers.__version__,
        }

    @torch.inference_mode()
    def translate(self, texts, batch_size, beam_size, direction):
        if direction != self.direction or min(batch_size, beam_size) < 1:
            raise ValueError("Expected the selected model direction and positive decoding sizes.")
        inputs = [f"{self.tag} {text}" for text in texts] if self.tag else texts
        ids = self.tokenizer(inputs, add_special_tokens=False, verbose=False)["input_ids"]
        max_len = self.evaluation_metadata["source_max_tokens"]
        self.evaluation_metadata["truncated_sources"] = sum(len(tokens) + 1 > max_len for tokens in ids)
        encoded = [tokens[:max_len - 1] + [self.tokenizer.eos_token_id] for tokens in ids]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        outputs = [""] * len(order)
        capped = 0
        for start in tqdm(range(0, len(order), batch_size), desc=f"OPUS-MT {direction}", unit="batch"):
            indices = order[start:start + batch_size]
            batch = self.tokenizer.pad({"input_ids": [encoded[i] for i in indices]}, return_tensors="pt")
            sequences = self.model.generate(**batch.to(self.device), num_beams=beam_size,
                                            max_length=self.evaluation_metadata["target_max_tokens"],
                                            length_penalty=0.6, do_sample=False).cpu()
            if sequences.shape[1] == self.evaluation_metadata["target_max_tokens"]:
                capped += int(sequences[:, -1].ne(self.tokenizer.pad_token_id).sum())
            decoded = self.tokenizer.batch_decode(sequences, skip_special_tokens=True)
            for i, text in zip(indices, decoded, strict=True):
                outputs[i] = text
        self.evaluation_metadata["outputs_at_length_limit"] = capped
        return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=MODELS, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Prepared mixed English/Chinese corpus")
    parser.add_argument("--output-dir", type=Path, help="Directory for direction-specific results")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true", help="Use only previously cached model files")
    parser.set_defaults(checkpoint=None)
    args = parser.parse_args()
    if args.output_dir is None:
        suffix = "mixed" if args.data_dir.resolve() == DATA_DIR else args.data_dir.resolve().name
        args.output_dir = PROJECT_ROOT / "runs" / "opus-mt" / f"eval-{suffix}"
    torch.set_num_threads(4)
    translator = OpusTranslator(args.direction, args.device, args.offline)
    evaluate(args, translator=translator, model_name="OPUS-MT (pretrained)", model_id=translator.model_id)
