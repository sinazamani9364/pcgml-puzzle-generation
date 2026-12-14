"""Perturbed OCW walls: real walls broken in a known way, so the verifier should reject them.

The six hand-made controls (conngen.data.controls) show the verifier CAN reject; these measure
how OFTEN it does, at the same time as OCW walls measure how often it wrongly rejects.

  wrong_member  one word of one group replaced by a word from another wall of the same split
                (expect: the setter's group no longer holds -> fail)
  swap          two words in different groups exchanged (expect: fail)

Words the verifier already flagged as red herrings (ticked in two columns) are never swapped,
so a swap does not land on a word that genuinely fits both groups.
"""

from __future__ import annotations

import random

from conngen.data.ocw import find_issues
from conngen.puzzle import key, make_board

KINDS = ("wrong_member", "swap")


def _puzzle(wall: dict, kind: str, groups: list[list[str]], detail: str) -> dict:
    pid = f"pt-{kind}-{wall['id']}"
    gs = [
        {"id": f"{pid}_{i}", "connection": g["connection"], "words": list(ws), "position": None, "found": None, "named": None}
        for i, (g, ws) in enumerate(zip(wall["groups"], groups))
    ]
    board = make_board(gs, seed=pid)
    return {
        "id": pid,
        "source": "perturbation",
        "kind": kind,
        "wall": wall["id"],
        "split": wall["split"],
        "board": board,
        "groups": gs,
        "issues": find_issues(board, gs),
        "expect": "fail",
        "why": detail,
    }


def build_perturbations(walls: list[dict], herrings: dict[str, set[str]], splits=("validation", "test"), seed: int = 0) -> list[dict]:
    """One wrong_member and one swap per clean wall of `splits`. herrings: wall id -> word keys."""
    out = []
    for split in splits:
        pool = [w for w in walls if w["split"] == split and not w.get("issues") and len(w["groups"]) == 4]
        for w in pool:
            rng = random.Random(f"{seed}:{w['id']}")
            words = [list(g["words"]) for g in w["groups"]]
            on_board = {key(x) for ws in words for x in ws}
            flagged = herrings.get(w["id"], set())

            # wrong_member: an outsider from another wall of the same split
            for _ in range(50):
                other = rng.choice(pool)
                if other["id"] == w["id"]:
                    continue
                gi, wi = rng.randrange(4), rng.randrange(4)
                new = rng.choice(rng.choice(other["groups"])["words"])
                if key(new) in on_board:
                    continue
                ws = [list(x) for x in words]
                old, ws[gi][wi] = ws[gi][wi], new
                p = _puzzle(w, "wrong_member", ws, f"{old!r} in {w['groups'][gi]['connection']!r} replaced by {new!r} (wall {other['id']})")
                if not p["issues"]:
                    out.append(p)
                    break

            # swap: two non-herring words of different groups
            for _ in range(50):
                gi, gj = rng.sample(range(4), 2)
                a, b = rng.randrange(4), rng.randrange(4)
                if key(words[gi][a]) in flagged or key(words[gj][b]) in flagged:
                    continue
                ws = [list(x) for x in words]
                ws[gi][a], ws[gj][b] = ws[gj][b], ws[gi][a]
                p = _puzzle(w, "swap", ws, f"{words[gi][a]!r} ({w['groups'][gi]['connection']!r}) swapped with {words[gj][b]!r} ({w['groups'][gj]['connection']!r})")
                if not p["issues"]:
                    out.append(p)
                    break
    return out
