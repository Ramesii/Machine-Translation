"""Translate Chinese to English or English to Chinese with a bilingual MT checkpoint."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from torch.nn.utils.rnn import pad_sequence

from english_vocabulary import load_training_words
from model import TransformerMT
from project_paths import default_checkpoint
from tokenizer import DIRECTIONS, PAD, Tokenizer


class Translator:
    def __init__(self, checkpoint: Path, device: str):
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Select --device cpu or install CUDA PyTorch.")
        # Training can replace best.pt between epochs. Hash the same snapshot we load.
        snapshot = checkpoint.read_bytes()
        self.checkpoint_sha256 = hashlib.sha256(snapshot).hexdigest()
        state = torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True)
        self._checkpoint = checkpoint.resolve()
        self._training_args = state.get("args", {})
        self._train_size = state.get("train_size")
        self.training_corpus = state.get("corpus", {})
        self._packed_words = state.get("english_training_words_zlib")
        self._words_lock = Lock()
        self._words_loaded = False
        self._training_words = None
        if set(state.get("directions", ())) != set(DIRECTIONS):
            raise ValueError(f"{checkpoint} is not a bidirectional Chinese-English checkpoint. "
                             "Use a best.pt produced by train.py.")
        self.tokenizer = Tokenizer(state["tokenizer_bytes"])
        self.model = TransformerMT(**state["model_config"])
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.epoch = state["epoch"]

    def english_training_vocabulary(self) -> frozenset[str] | None:
        """Load whole English words once for this exact checkpoint when requested."""
        with self._words_lock:
            if not self._words_loaded:
                self._training_words = load_training_words(
                    self._packed_words, self._checkpoint, self._training_args, self.training_corpus, self._train_size
                )
                self._words_loaded = True
            return self._training_words

    @torch.inference_mode()
    def translate(self, texts: list[str], batch_size: int, beam_size: int,
                  direction: str = "zh-en") -> list[str]:
        if min(batch_size, beam_size) < 1:
            raise ValueError("Batch size and beam size must be positive.")
        if direction not in DIRECTIONS:
            raise ValueError(f"Unknown translation direction: {direction!r}")
        target = direction.split("-")[1]
        encoded = {i: torch.tensor(self.tokenizer.encode_source(text, target, self.model.max_len))
                   for i, text in enumerate(texts) if text.strip()}
        # Batch similar lengths together, then restore the original sentence order.
        order = sorted(encoded, key=lambda i: len(encoded[i]))
        predictions = [""] * len(texts)
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            src = pad_sequence([encoded[i] for i in ids], batch_first=True, padding_value=PAD)
            generated = self.model.generate(src.to(self.device), beam_size=beam_size)
            for i, tokens in zip(ids, generated.tolist(), strict=True):
                predictions[i] = self.tokenizer.decode(tokens)
        return predictions


def add_inference_options(parser):
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint(),
                        help="Model weights (default: latest mixed model)")
    parser.add_argument("--direction", choices=DIRECTIONS, default="zh-en",
                        help="zh-en for Chinese to English (default), en-zh for English to Chinese")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--beam-size", type=int, default=1, help="1 for greedy decoding")
    parser.add_argument("--batch-size", type=int, default=64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_options(parser)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", help="One sentence in the source language")
    inputs.add_argument("--input", type=Path, help="UTF-8 text file, one sentence per line")
    parser.add_argument("--output", type=Path, help="Write translations to a UTF-8 file")
    parser.add_argument("--correct-spelling", action="store_true",
                        help="Correct common English misspellings before en-zh translation")
    args = parser.parse_args()
    torch.set_num_threads(4)
    texts = [args.text] if args.text is not None else args.input.read_text(encoding="utf-8-sig").splitlines()
    if args.correct_spelling and args.direction == "en-zh":
        from spell_correction import correct_english_spelling
        texts = [correct_english_spelling(text)[0] for text in texts]
    translator = Translator(args.checkpoint, args.device)
    translated = translator.translate(texts, args.batch_size, args.beam_size, args.direction)
    output = "".join(line + "\n" for line in translated)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
