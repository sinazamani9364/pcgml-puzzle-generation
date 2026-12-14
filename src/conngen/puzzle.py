"""Small helpers shared by every component that touches a puzzle dict.

The puzzle schema is documented in `conngen.data.ocw`. Words are compared by
`key()` (case- and whitespace-insensitive) everywhere so that model output
like "dr riviera" matches the board word "Dr Riviera".
"""

from __future__ import annotations

import random
import re
import unicodedata

_WS = re.compile(r"\s+")


def key(word: str) -> str:
    """Canonical comparison key for a board word."""
    w = unicodedata.normalize("NFKC", str(word)).casefold().strip()
    w = w.replace("’", "'").replace("‘", "'")
    return _WS.sub(" ", w)


def letters(word: str) -> str:
    """Lower-case letters only (for hidden-word and anagram checks)."""
    return "".join(c for c in key(word) if c.isalpha())


def intended_partition(puzzle: dict) -> frozenset[frozenset[str]]:
    """The intended solution as a set of word-key sets."""
    return frozenset(frozenset(key(w) for w in g["words"]) for g in puzzle["groups"])


def board_keys(puzzle: dict) -> list[str]:
    return [key(w) for w in puzzle["board"]]


def display_map(puzzle: dict) -> dict[str, str]:
    """key -> board spelling."""
    return {key(w): w for w in puzzle["board"]}


def make_board(groups: list[dict], seed: int | None = None) -> list[str]:
    """Shuffle the 16 solution words into a board (the generator never writes the board)."""
    words = [w for g in groups for w in g["words"]]
    random.Random(seed).shuffle(words)
    return words


def is_clean(puzzle: dict) -> bool:
    return not puzzle.get("issues") and len({key(w) for w in puzzle["board"]}) == 16
