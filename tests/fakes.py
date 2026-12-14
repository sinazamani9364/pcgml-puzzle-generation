"""Puzzle fixtures for tests. The fake model backend lives in conngen.llm.fake."""

from __future__ import annotations

from conngen.llm.fake import FakeBackend  # noqa: F401  (re-exported for tests)


def puzzle(groups: list[tuple[str, list[str]]], pid: str = "t") -> dict:
    gs = [{"id": f"{pid}_{i}", "connection": c, "words": ws, "position": i + 1} for i, (c, ws) in enumerate(groups)]
    return {"id": pid, "board": [w for _, ws in groups for w in ws], "groups": gs, "issues": []}


# The proposal's running example.
SAMPLE = puzzle(
    [
        ("FISH", ["BASS", "TROUT", "PERCH", "CARP"]),
        ("PARTS OF A SHOE", ["SOLE", "HEEL", "TONGUE", "EYELET"]),
        ("WAYS TO COMPLAIN", ["GRIPE", "MOAN", "WHINE", "BEEF"]),
        ("___BALL", ["FIRE", "SNOW", "EYE", "HAIR"]),
    ],
    "sample",
)

SAMPLE_LEXICON = {
    "FISH": {"BASS", "TROUT", "PERCH", "CARP", "SOLE"},
    "PARTS OF A SHOE": {"SOLE", "HEEL", "TONGUE", "EYELET"},
    "WAYS TO COMPLAIN": {"GRIPE", "MOAN", "WHINE", "BEEF", "CARP"},
    "___BALL": {"FIRE", "SNOW", "EYE", "HAIR"},
    "BODY PARTS": {"EYE", "HAIR", "HEEL", "TONGUE", "SOLE"},
}
