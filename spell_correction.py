"""Conservative offline correction of common misspellings in English prose."""

import re
from functools import lru_cache
from importlib.resources import files

from english_vocabulary import ENGLISH_WORD, normalize_english_word


# Match technical spans before words so an apparent typo inside one stays intact.
_TOKEN = re.compile(
    r"""
    ```[\s\S]*?(?:```|\Z) | `[^`\r\n]*`
    | (?:https?://|ftp://|www\.)[^\s<>]+
    | (?:[\w-]+\.)+[a-z]{2,}(?=[/?\#])[^\s<>]+
    | \b\w+(?:[.+-]\w+)*@[\w.-]+
    | (?:[a-z]:[\\/]|(?<!\w)(?:~|\.{1,2})?[\\/])[^\s<>]+
    | <[/!]?[a-z][^<>\r\n]*> | \$[^$\r\n]+\$
    | \b[a-z_]\w*\([^()\r\n]*\)
    | (?P<word>\w+(?:['’./@+\\‐‑-]\w+)*)
    """,
    re.IGNORECASE | re.VERBOSE,
)
_GREETING = re.compile(r"\s*(?:\Z|[.!?,]|(?:there|everyone|world|wolrd|again)\b)", re.I)
_ENGLISH_PHRASE = re.compile(r"[a-z]+(?:[ '-][a-z]+)*")
_PROSE_TOKEN = re.compile(r"[a-zA-Z]+(?:['’‐‑-][a-zA-Z]+)*")


@lru_cache(maxsize=1)
def _dictionary() -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    table = {}
    alternatives = {}
    dictionary = files("codespell_lib.data").joinpath("dictionary.txt")
    with dictionary.open(encoding="utf-8") as entries:
        for entry in entries:
            wrong, _, right = entry.strip().partition("->")
            if not (len(wrong) >= 3 and wrong.isascii() and wrong.isalpha() and wrong.islower()):
                continue
            if right.isascii() and right.isalpha() and right.islower():
                table[wrong] = right
            else:
                # The final field after a comma is a codespell note, possibly empty.
                # Require an explicit choice between at least two plain English forms.
                candidate_text, separator, _note = right.rpartition(",")
                if separator:
                    choices = tuple(dict.fromkeys(x.strip() for x in candidate_text.split(",")))
                    if len(choices) > 1 and all(_ENGLISH_PHRASE.fullmatch(x) for x in choices):
                        alternatives[wrong] = choices
    table.update({"qusetion": "question", "tomorow": "tomorrow", "helllo": "hello"})
    return table, alternatives


def _sentence_start(text: str, index: int) -> bool:
    while index and text[index - 1] in " \t\"'“‘([{":
        index -= 1
    return not index or text[index - 1] in ".!?\r\n。！？"


def correct_english_spelling(text: str, *, suggestions: list[dict] | None = None,
                             word_warnings: dict | None = None,
                             training_vocabulary: frozenset[str] | None = None) -> tuple[str, dict[str, str]]:
    """Inspect the original spelling, optionally collecting alternatives and word warnings."""
    changes = {}
    table, alternatives = _dictionary()

    def replace(match):
        word = match["word"]
        if not word:
            return match[0]
        if word_warnings is not None and training_vocabulary is not None and _PROSE_TOKEN.fullmatch(word):
            for part in ENGLISH_WORD.finditer(word):
                spelling = part.group()
                key = normalize_english_word(spelling)
                if key not in training_vocabulary and key not in word_warnings:
                    word_warnings[key] = {"word": spelling, "kind": "unseen"}
        if not word.isascii() or not word.isalpha():
            return word
        capitalized = not word.islower()
        if capitalized and (not word.istitle() or not _sentence_start(text, match.start())):
            return word
        key = word.lower()
        fixed = table.get(key)
        # "HELO" is an SMTP command and "helo" also has other meanings.
        if key == "helo" and _sentence_start(text, match.start()) and _GREETING.match(text, match.end()):
            fixed = "hello"
        if word_warnings is not None and (fixed or key in alternatives):
            word_warnings[key] = {"word": word, "kind": "possible_typo"}
        if not fixed:
            if suggestions is not None and key in alternatives:
                choices = alternatives[key]
                suggestions.append({
                    "word": word, "start": match.start(), "end": match.end(),
                    "candidates": [choice.capitalize() if capitalized else choice for choice in choices],
                })
            return word
        if capitalized:
            fixed = fixed.capitalize()
        changes[word] = fixed
        return fixed

    return _TOKEN.sub(replace, text), changes
