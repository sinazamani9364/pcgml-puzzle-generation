"""Teacher seed: an open-weight 70B writes candidate puzzles from a sampled spec (proposal, Stage 1).

Spec per request: four category types from the proposal's six, a misdirection level (none / low /
high red herrings), and three random "inspiration" words to spread topics (a deterministic 70B
otherwise repeats a few favourite categories). The model plans, writes the four category names
first, then the words (proposal: "categories first", so it can pick words that fit two
categories). Code builds the board; the verifier and difficulty model label the survivors.

    sample_spec(rng) -> spec;  ask_teacher(llm, model, spec, sample) -> puzzle | None
"""

from __future__ import annotations

import logging
import random

from conngen.llm import LLM
from conngen.puzzle import key, make_board

log = logging.getLogger("conngen.teacher")

TYPES = {
    "semantic": "semantic class (e.g. FISH: bass, trout, perch, carp)",
    "synonym": "synonyms or slang (e.g. WAYS TO COMPLAIN: gripe, moan, whine, beef)",
    "fill_blank": "fill-in-the-blank, written ___X or X___ (e.g. ___BALL: fire, snow, eye, hair)",
    "hidden": "hidden word (e.g. HIDDEN ANIMALS: scatter, pigment, crowbar, ratify)",
    "sound": "sound-based: homophones, rhymes or letter sounds (e.g. SOUND LIKE LETTERS: sea, tea, why, eye)",
    "proper_name": "proper-name set (e.g. BEATLES: John, Paul, George, Ringo)",
}
HERRINGS = {
    "none": "Make the four groups cleanly separate: no word should plausibly fit another group.",
    "low": "Include one or two red herrings: words that plausibly fit a second group on the board.",
    "high": "Include three or more red herrings, and if you can, a tempting false group of four "
    "words that looks connected but is not one of the answers.",
}

SYSTEM = "You are an expert puzzle setter who writes fair, clever word-grouping puzzles in the style of the NYT's Connections."

TEMPLATE = """Write a new word-grouping puzzle: 16 words that split into exactly four groups of four.

Rules:
- Each word belongs to exactly one group, and there must be only ONE way to split the 16 words into
  four valid groups. Overlap is fine (a word that seems to fit two groups), but two words must never
  be able to swap groups and still leave four valid groups.
- 16 different words. Single words or short common phrases; no word may contain another board word.
- Use general knowledge familiar to North American adults; avoid obscure trivia.
- Every group must be easy to verify once revealed, even if it is hard to spot.

Group types to use, one group each:
{types}

Misdirection: {herrings}

For variety, let these words inspire your topics (they need not appear): {inspiration}.

First write a short plan (under 60 words): the four categories and which words create misdirection.
Then give the four category names, then each group's four words."""


def sample_spec(rng: random.Random, inspiration_pool: list[str]) -> dict:
    return {
        "types": [rng.choice(list(TYPES)) for _ in range(4)],
        "herrings": rng.choice(list(HERRINGS)),
        "inspiration": rng.sample(inspiration_pool, 3),
    }


def _schema() -> dict:
    group = {
        "type": "object",
        "properties": {
            "connection": {"type": "string"},
            "words": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
        },
        "required": ["connection", "words"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "plan": {"type": "string"},
            "categories": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
            "groups": {"type": "array", "items": group, "minItems": 4, "maxItems": 4},
        },
        "required": ["plan", "categories", "groups"],
        "additionalProperties": False,
    }


def prompt(spec: dict) -> list[dict]:
    types = "\n".join(f"{i + 1}. {TYPES[t]}" for i, t in enumerate(spec["types"]))
    user = TEMPLATE.format(types=types, herrings=HERRINGS[spec["herrings"]], inspiration=", ".join(spec["inspiration"]))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def structural_issues(groups: list[dict]) -> list[str]:
    """Cheap checks before the verifier: shape, duplicates, a board word inside another."""
    issues = []
    if len(groups) != 4 or any(len(g["words"]) != 4 for g in groups):
        issues.append("wrong shape")
    words = [key(w) for g in groups for w in g["words"]]
    if len(set(words)) != len(words):
        issues.append("duplicate word")
    if any(not w or len(w) > 30 for w in words):
        issues.append("empty or overlong word")
    for a in set(words):
        for b in set(words):
            if a != b and len(a) >= 3 and f" {a} " in f" {b} ":
                issues.append(f"{a!r} inside {b!r}")
    if len({key(g["connection"]) for g in groups}) != len(groups):
        issues.append("duplicate connection")
    return issues


def ask_teacher(llm: LLM, model: str, spec: dict, sample: int, pid: str, temperature: float = 0.9) -> dict:
    """One candidate in the normalized puzzle schema (conngen.data.ocw), with `spec` and `issues`."""
    out = llm.chat_json(model, prompt(spec), json_schema=_schema(), temperature=temperature, max_tokens=700, sample=sample)
    groups = [
        {
            "id": f"{pid}_{i}",
            "connection": str(g.get("connection", "")).strip(),
            "type_requested": spec["types"][i] if i < len(spec["types"]) else None,
            "words": [str(w).strip() for w in g.get("words", [])],
            "position": None,
            "found": None,
            "named": None,
        }
        for i, g in enumerate(out.get("groups", [])[:4])
        if isinstance(g, dict)
    ]
    issues = structural_issues(groups)
    return {
        "id": pid,
        "source": "teacher",
        "teacher": model,
        "split": "seed",
        "spec": spec,
        "plan": str(out.get("plan", ""))[:600],
        "board": make_board(groups, seed=pid) if not issues else [w for g in groups for w in g["words"]],
        "groups": groups,
        "issues": issues,
    }
