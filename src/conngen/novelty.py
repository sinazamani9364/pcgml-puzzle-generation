"""Near-copy check against the fine-tuning sources: a group that shares >= 3 of its 4 words with a source
group is a copy. Used by generation (reject and resample), composition (drop from the pool) and the
final comparison (--novel). The stage-3 generator reproduced many PoC training groups (74% of its
candidates had one), which the original OCW-only check missed."""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from conngen.puzzle import key

ROOT = Path(__file__).resolve().parents[2]
OCW_ONLY = ("data/processed/ocw.jsonl",)
TRAIN_SETS = OCW_ONLY + ("outputs/generated/seed1.jsonl", "outputs/generated/poc_gen.jsonl",
                         "outputs/generated/poc_qwen8b.jsonl")


@lru_cache(maxsize=None)
def source_index(paths: tuple[str, ...] = TRAIN_SETS) -> dict[str, frozenset[frozenset]]:
    """word key -> source groups (word-key sets) containing it."""
    idx: dict[str, set[frozenset]] = defaultdict(set)
    for path in paths:
        f = ROOT / path
        for l in (f.read_text().splitlines() if f.exists() else []):
            for g in json.loads(l).get("groups", []):
                ks = frozenset(key(w) for w in g["words"])
                for k in ks:
                    idx[k].add(ks)
    return {k: frozenset(v) for k, v in idx.items()}


def near_copy(words, idx: dict | None = None) -> bool:
    """words: a group's words (or their keys)."""
    idx = source_index() if idx is None else idx
    ks = frozenset(key(w) for w in words)
    return any(len(ks & t) >= 3 for k in ks for t in idx.get(k, ()))


def board_has_copy(p: dict, idx: dict | None = None) -> bool:
    return any(near_copy(g["words"], idx) for g in p["groups"])
