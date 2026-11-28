"""Translate web form and document blocks without truncating source text."""

import re
from collections.abc import Callable, Iterator

import regex

from spell_correction import correct_english_spelling
from tokenizer import DIRECTIONS
from translate import Translator


_BATCH_SIZE = 8
_LINE_BREAK = re.compile(r"(\r\n|[\r\n\u0085\u2028\u2029])")
_SENTENCE_END = re.compile(r"""([。！？!?…]+|\.+)["'”’」』）)\]]*\s*""")
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|e\.g|i\.e|[A-Z])$", re.I)
_CLAUSE_END = re.compile(r"[,;:，；：、—]+\s*")
_WORD_END = re.compile(r"\s+")
_HAN = regex.compile(r"\p{Script=Han}")
_LATIN_LETTER = regex.compile(r"[\p{Script=Latin}&&\p{Letter}]", regex.VERSION1)
_IDENTIFIER = re.compile(
    r"(?:</?[\w:-]+>|[A-Za-z]\d+|[A-Za-z]\w*_\w+|BOS|EOS|PAD|UNK|"
    r"https?://\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]+)"
)
_ASSIGNMENT = re.compile(r"[\w.ˆ^]+(?:\([^()]*\))?\s*(?:=|≤|≥|≈)\s*\S")
_CALL = re.compile(r"[A-Za-z]\w*\([^()]*\)(?:\s*\(\d+(?:\.\d+)*\))?")


def _sentences(line: str) -> Iterator[str]:
    start = 0
    for match in _SENTENCE_END.finditer(line):
        if match[1] == ".":
            # Skip periods inside decimals/URLs and immediately after abbreviations.
            after = match.end(1)
            if after < len(line) and line[after].isalnum():
                continue
            if _ABBREVIATION.search(line[max(start, match.start() - 12):match.start()]):
                continue
        yield line[start:match.end()]
        start = match.end()
    if start < len(line):
        yield line[start:]


def _fit_sentence(text: str, fits: Callable[[str], bool]) -> Iterator[str]:
    if fits(text):
        yield text
        return
    if len(text) <= 1:
        raise ValueError("The source token budget is too small for a single character.")
    # Choose a boundary near the midpoint to keep recursion shallow even for
    # unpunctuated English words, Chinese paragraphs and byte-fallback pieces.
    middle = len(text) // 2
    low, high = max(1, len(text) // 4), min(len(text) - 1, len(text) - len(text) // 4)
    cut = middle
    for boundary in (_CLAUSE_END, _WORD_END):
        positions = (m.end() for m in boundary.finditer(text, low - 1, high))
        nearest = min(positions, key=lambda pos: abs(pos - middle), default=None)
        if nearest is not None:
            cut = nearest
            break
    yield from _fit_sentence(text[:cut], fits)
    yield from _fit_sentence(text[cut:], fits)


def _chunks(line: str, fits: Callable[[str], bool]) -> Iterator[str]:
    if fits(line):
        yield line
    else:
        for sentence in _sentences(line):
            yield from _fit_sentence(sentence, fits)


def _join_line(translations: list[str], direction: str) -> str:
    if len(translations) == 1:
        return translations[0]
    words = [s.strip() for s in translations if s.strip()]
    if direction == "zh-en":
        return " ".join(words)
    pieces = []
    for i, word in enumerate(words):
        # A space separates adjacent Latin words embedded in Chinese output.
        if i and words[i - 1][-1].isascii() and words[i - 1][-1].isalnum() and (
            word[0].isascii() and word[0].isalnum()
        ):
            pieces.append(" ")
        pieces.append(word)
    return "".join(pieces)


def _keep_document_line(line: str, direction: str) -> bool:
    has_han = _HAN.search(line) is not None
    if direction == "zh-en":
        return not has_han
    if _LATIN_LETTER.search(line):
        # Keep standalone identifiers and equations. A surrounding sentence or a
        # mixed Chinese/English label still goes through translation.
        text = line.strip()
        return not has_han and (
            _IDENTIFIER.fullmatch(text) is not None or _CALL.fullmatch(text) is not None or
            (_ASSIGNMENT.match(text) is not None and not re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}", text))
        )
    return has_han or not any(char.isalpha() for char in line)


def translate_blocks(translator: Translator, blocks: list[str], direction: str,
                     *, preserve_target: bool = False, spelling_changes: dict[str, str] | None = None,
                     spelling_suggestions: list[dict] | None = None, word_warnings: dict | None = None) -> list[str]:
    """Translate blocks. Collecting source word warnings is independent of applying corrections."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown translation direction: {direction!r}")
    budget = translator.model.max_len - 3  # BOS + target-language tag + EOS
    vocabulary = translator.english_training_vocabulary() if direction == "en-zh" and word_warnings is not None else None

    def fits(text: str) -> bool:
        return len(translator.tokenizer.processor.encode(text)) <= budget

    def correct_spelling(text: str) -> str:
        if direction != "en-zh" or (spelling_changes is None and word_warnings is None):
            return text
        corrected, changes = correct_english_spelling(
            text, suggestions=spelling_suggestions if spelling_changes is not None else None,
            word_warnings=word_warnings, training_vocabulary=vocabulary,
        )
        if spelling_changes is None:
            return text
        spelling_changes.update(changes)
        return corrected

    # Line lists gather generated chunks; intervening strings hold literal breaks
    # and blank lines. Only one small inference batch holds pending source chunks.
    rendered: list[list[str | list[str]]] = []
    pending: list[tuple[list[str], str]] = []

    def flush() -> None:
        sources = [text for _, text in pending]
        hypotheses = translator.translate(sources, _BATCH_SIZE, 3, direction)
        # Beam search can choose immediate EOS for an isolated phrase. Retry at
        # chunk level so a successful neighbour never masks a missing translation.
        missing = [i for i, (src, hyp) in enumerate(zip(sources, hypotheses, strict=True))
                   if src.strip() and not hyp.strip()]
        if missing:
            retries = translator.translate([sources[i] for i in missing], _BATCH_SIZE, 1, direction)
            marker = "[未译原文]" if direction == "en-zh" else "[Untranslated source]"
            for i, retry in zip(missing, retries, strict=True):
                hypotheses[i] = retry if retry.strip() else f"{marker} {sources[i].strip()}"
        for (line, _), hypothesis in zip(pending, hypotheses, strict=True):
            line.append(hypothesis)
        pending.clear()

    for block in blocks:
        parts = []
        rendered.append(parts)
        if not preserve_target:
            # Keep multi-line inline/fenced code spans in the text input together for spelling.
            block = correct_spelling(block)
        for line in _LINE_BREAK.split(block):
            if not line.strip() or (preserve_target and _keep_document_line(line, direction)):
                parts.append(line)
                continue
            if preserve_target:
                line = correct_spelling(line)
            translations: list[str] = []
            parts.append(translations)
            for chunk in _chunks(line, fits):
                pending.append((translations, chunk))
                if len(pending) == _BATCH_SIZE:
                    flush()
    if pending:
        flush()
    return ["".join(part if isinstance(part, str) else _join_line(part, direction) for part in parts)
            for parts in rendered]
