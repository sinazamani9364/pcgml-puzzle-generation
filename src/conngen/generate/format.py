"""Generator input/output format (proposal, "Puzzle format"), shared by training and sampling.

    INPUT:  tiers: [T1, T2, T3, T4] | herrings: high
    OUTPUT: CATEGORIES: FISH | PARTS OF A SHOE | WAYS TO COMPLAIN | ___BALL
            FISH: bass, trout, perch, carp
            PARTS OF A SHOE: sole, heel, tongue, eyelet
            ...

Groups are written easiest first, and the i-th tier in the input belongs to the i-th group, so a
requested tier can be compared with the measured tier of the same group. Category names are
upper-cased; words keep their case. Labels in training data are hindsight labels: the puzzle's
measured tiers and misdirection, not the request that produced it.
"""

from __future__ import annotations

import re

from conngen.puzzle import key

HERRING_LEVELS = ("none", "low", "high")


def spec_to_input(tiers: list[int], herrings: str) -> str:
    return f"tiers: [{', '.join(f'T{t}' for t in tiers)}] | herrings: {herrings}"


def parse_input(text: str) -> tuple[list[int], str]:
    m = re.match(r"tiers: \[(.*)\] \| herrings: (\w+)", text.strip())
    if not m:
        raise ValueError(f"bad input {text!r}")
    return [int(t.strip()[1:]) for t in m.group(1).split(",")], m.group(2)


def puzzle_to_output(groups: list[dict]) -> str:
    """groups: [{"connection", "words"}] already in tier order."""
    names = [g["connection"].strip().upper() for g in groups]
    lines = ["CATEGORIES: " + " | ".join(names)]
    lines += [f"{n}: {', '.join(w.strip() for w in g['words'])}" for n, g in zip(names, groups)]
    return "\n".join(lines)


def formattable(groups: list[dict]) -> bool:
    """False if a name or word would break the plain-text format."""
    for g in groups:
        if " | " in g["connection"] or "\n" in g["connection"]:
            return False
        if any(", " in w or "\n" in w or not w.strip() for w in g["words"]):
            return False
    return True


def parse_output(text: str) -> list[dict] | None:
    """[{"connection", "words"}] x4 in written order, or None if the text is not a full puzzle."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    cat_line = next((l for l in lines if l.upper().startswith("CATEGORIES:")), None)
    if cat_line is None:
        return None
    names = [n.strip() for n in cat_line.split(":", 1)[1].split(" | ")]
    if len(names) != 4 or len({key(n) for n in names}) != 4:
        return None
    groups = []
    rest = [l for l in lines if l is not cat_line]
    for n in names:
        line = next((l for l in rest if key(l).startswith(key(n) + ":")), None)
        if line is None:
            return None
        words = [w.strip() for w in line[len(n) + 1 :].split(",") if w.strip()]
        if len(words) != 4:
            return None
        groups.append({"connection": n, "words": words})
    return groups


BASE_SYSTEM = "You are an expert puzzle setter who writes fair, clever word-grouping puzzles in the style of the NYT's Connections."

BASE_TEMPLATE = """Write a word-grouping puzzle: 16 words that split into exactly four groups of four, with only
one valid way to split them. Overlap is allowed (a word that seems to fit two groups), but two words
must never be able to swap groups.

Request: {request}
- tiers: the difficulty of each group, in the order you write them. T1 = easiest (most direct),
  T4 = hardest (trickiest to spot, but obvious once revealed).
- herrings: how many red herrings (words that plausibly fit a second group on the board):
  none = 0, low = 1-2, high = 3 or more.

Write the four category names first, then each group's words, exactly in this format:
CATEGORIES: FISH | PARTS OF A SHOE | WAYS TO COMPLAIN | ___BALL
FISH: bass, trout, perch, carp
PARTS OF A SHOE: sole, heel, tongue, eyelet
WAYS TO COMPLAIN: gripe, moan, whine, beef
___BALL: fire, snow, eye, hair

Do not reuse the example's categories. Output only the puzzle."""


def base_messages(request: str) -> list[dict]:
    """One-step prompt for the untuned base model (baseline B2)."""
    return [{"role": "system", "content": BASE_SYSTEM}, {"role": "user", "content": BASE_TEMPLATE.format(request=request)}]


def finetuned_messages(request: str) -> list[dict]:
    """The fine-tuned model sees only the input line, as in training."""
    return [{"role": "user", "content": request}]
