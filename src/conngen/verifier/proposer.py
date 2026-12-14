"""Adversarial search for hidden groups (proposal, "Adversarial search (open world)").

A proposer model sees the board and the intended solution and tries to find
other groups of exactly four board words with a connection not among the
intended ones. Several samples at temperature 0.8 widen the search.
"""

from __future__ import annotations

import logging

from conngen.llm import LLM
from conngen.puzzle import display_map, key

log = logging.getLogger("conngen.verifier.proposer")

PROPOSER_SYSTEM = (
    "You are an expert puzzle tester. Your job is to break word-grouping puzzles by finding "
    "alternative groups the setter did not intend."
)

PROPOSER_TEMPLATE = """Here is a word-grouping puzzle: 16 words that the setter splits into four groups of four.

Board:
{board}

Intended solution:
{solution}

Find up to {k} OTHER groups of exactly four words from this board that share a genuine connection which is NOT one of the intended connections above. Good finds mix words from different intended groups, e.g. four words that are all body parts, all fish, all start with the same prefix, all complete the same phrase, all hide the same kind of word, or all sound like something.
Rules:
- Use only words from the board, spelled exactly as shown. Exactly four distinct words per group.
- Do not repeat an intended group or rename an intended connection.
- Only propose connections that a fair-minded solver would accept; quality over quantity.

Return JSON: {{"groups": [{{"connection": "...", "words": ["...", "...", "...", "..."]}}]}}"""


def _schema(k: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "groups": {
                "type": "array",
                "maxItems": k,
                "items": {
                    "type": "object",
                    "properties": {
                        "connection": {"type": "string"},
                        "words": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
                    },
                    "required": ["connection", "words"],
                },
            }
        },
        "required": ["groups"],
    }


def propose(llm: LLM, model: str, puzzle: dict, samples: int = 3, k: int = 5, temperature: float = 0.8) -> list[dict]:
    """Valid, de-duplicated proposals: [{"connection", "words" (keys), "samples": [ids]}]."""
    board = " | ".join(puzzle["board"])
    solution = "\n".join(f"- {g['connection']}: {', '.join(g['words'])}" for g in puzzle["groups"])
    messages = [
        {"role": "system", "content": PROPOSER_SYSTEM},
        {"role": "user", "content": PROPOSER_TEMPLATE.format(board=board, solution=solution, k=k)},
    ]

    def one(s: int):
        try:
            return s, llm.chat_json(model, messages, json_schema=_schema(k), temperature=temperature, max_tokens=700, sample=s)
        except Exception as e:  # noqa: BLE001
            log.warning("proposer sample %d failed: %s", s, e)
            return s, None

    on_board = display_map(puzzle)
    intended_sets = {frozenset(key(w) for w in g["words"]) for g in puzzle["groups"]}
    intended_names = {key(g["connection"]) for g in puzzle["groups"]}
    merged: dict[frozenset, dict] = {}
    for s, out in llm.map(one, range(samples), max_workers=samples):
        groups = (out or {}).get("groups", []) if isinstance(out, dict) else []
        for g in groups[:k]:
            if not isinstance(g, dict):
                continue
            words = [key(w) for w in g.get("words", []) if isinstance(w, str)]
            conn = str(g.get("connection", "")).strip()
            ws = frozenset(words)
            if len(words) != 4 or len(ws) != 4 or not ws <= on_board.keys():
                continue  # hallucinated or malformed
            if ws in intended_sets or key(conn) in intended_names or not conn:
                continue
            if ws in merged:
                merged[ws]["samples"].append(s)
            else:
                merged[ws] = {"connection": conn, "words": sorted(ws), "samples": [s]}
    return list(merged.values())
