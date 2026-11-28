"""Shared SentencePiece BPE for English and Chinese."""

from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import sentencepiece as spm


PAD, UNK, BOS, EOS = 0, 1, 2, 3
DIRECTIONS = ("zh-en", "en-zh")
TARGET_TAGS = {"en": "<2en>", "zh": "<2zh>"}


class Tokenizer:
    def __init__(self, model_path: str | Path | bytes):
        proto = model_path if isinstance(model_path, bytes) else Path(model_path).read_bytes()
        self.processor = spm.SentencePieceProcessor(model_proto=proto)
        ids = (self.processor.pad_id(), self.processor.unk_id(),
               self.processor.bos_id(), self.processor.eos_id())
        if ids != (PAD, UNK, BOS, EOS):
            raise ValueError("SentencePiece special IDs do not match the translation model.")
        # Older unidirectional checkpoints have no language tags.
        self.target_ids = {lang: self.processor.piece_to_id(tag) for lang, tag in TARGET_TAGS.items()
                           if self.processor.piece_to_id(tag) != UNK}

    @property
    def vocab_size(self) -> int:
        return self.processor.get_piece_size()

    @classmethod
    def train(cls, sentences: Iterable[str], model_path: str | Path,
              vocab_size: int = 8000) -> "Tokenizer":
        """Fit BPE to a stream containing both sides of the training pairs."""
        buffer = BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(sentences), model_writer=buffer, model_type="bpe",
            vocab_size=vocab_size, character_coverage=0.9995, hard_vocab_limit=False,
            byte_fallback=True, normalization_rule_name="identity",
            user_defined_symbols=list(TARGET_TAGS.values()),
            pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
            shuffle_input_sentence=False, num_threads=1, minloglevel=1,
        )
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            output.write(buffer.getvalue())
        Path(output.name).replace(path)
        return cls(path)

    def encode(self, text: str, max_len: int = 128) -> list[int]:
        """Truncate content to reserve space for both boundary tokens."""
        if max_len < 2:
            raise ValueError("max_len must allow space for BOS and EOS.")
        return [BOS, *self.processor.encode(text)[:max_len - 2], EOS]

    def tag_source(self, encoded: list[int], target_lang: str, max_len: int) -> list[int]:
        """Insert a target-language tag immediately after BOS and keep the final EOS."""
        if target_lang not in self.target_ids:
            raise ValueError(f"No target tag for {target_lang!r} in this tokenizer.")
        if max_len < 3:
            raise ValueError("Tagged input requires BOS, target tag and EOS.")
        return [BOS, self.target_ids[target_lang], *encoded[1:-1][:max_len - 3], EOS]

    def encode_source(self, text: str, target_lang: str, max_len: int = 128) -> list[int]:
        return self.tag_source(self.encode(text, max_len), target_lang, max_len)

    def decode(self, ids: Iterable[int]) -> str:
        pieces = []
        for value in ids:
            token = int(value)
            if token == EOS:
                break
            if token not in (PAD, BOS):
                pieces.append(token)
        return self.processor.decode(pieces)
