"""Re-decide a verifier verdict offline from stored votes, under a different decision rule.

The verifier stores every judge's vote on every cell (results.jsonl "columns"), so a new rule
needs no new model calls for the cells already judged. Extra votes from scripts/extra_votes.py add
a fourth judge on the intended columns and fairness votes on the intended groups.

Rule (Rule dataclass):
  own_min     an intended word joins its own column when (judge votes + extra member votes) >=
              own_min, or the code check says it fits. The PoC verifier: own_min=2, no extras.
  extra       which extra models' member votes count (e.g. ["llama70"]); [] = the original panel
  fair_min    reject a puzzle whose weakest intended group has fewer than fair_min "fair" votes
              (over fair_models); None = no fairness filter
Other cells (a word in another group's column, proposed hidden groups) keep their stored ticks:
the 3/3 rule for those already keeps false alternatives out.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from conngen.puzzle import board_keys, intended_partition, key
from conngen.verifier import exact_cover


@dataclass(frozen=True)
class Rule:
    own_min: int = 2
    extra: tuple[str, ...] = ()
    fair_min: int | None = None
    fair_models: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        s = f"own>={self.own_min} of {3 + len(self.extra)}" + (f" (+{'+'.join(self.extra)})" if self.extra else "")
        if self.fair_min is not None:
            s += f", fair>={self.fair_min} of {len(self.fair_models)}"
        return s


CURRENT = Rule()
RULE_PATH = Path(__file__).resolve().parents[3] / "outputs" / "verifier" / "rule.json"


WEIGHTED_PATH = RULE_PATH.parent / "weighted_report.json"


def load_weighted(path: Path = WEIGHTED_PATH):
    """The reliability-weighted rule (scripts/verifier_weighted.py): logistic score over the four judges'
    own-group votes (+1 yes / -1 no / 0 missing) >= the validation-chosen threshold.
    Returns (own_ok, own_models, label) for redecide(..., CURRENT, own_ok=, own_models=)."""
    rep = json.loads(path.read_text())
    models = tuple(rep["models"])
    w = [rep["weights"][m] for m in models]
    b, t = rep["intercept"], rep["threshold"]

    def own_ok(v: dict) -> bool:
        x = [0.0 if v.get(m) is None else (1.0 if v[m] else -1.0) for m in models]
        return sum(a * c for a, c in zip(w, x)) + b >= t

    extra = tuple(m for m in models if m in ("llama70",))
    return own_ok, extra, "weighted (LR over " + "+".join(models) + ")"


def save_rule(rule: Rule, path: Path = RULE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(rule), indent=2))


def load_rule(path: Path = RULE_PATH) -> Rule:
    """The chosen rule (scripts/verifier_rules.py), or the PoC rule if none was chosen yet."""
    if not path.exists():
        return CURRENT
    d = json.loads(path.read_text())
    return Rule(own_min=d["own_min"], extra=tuple(d["extra"]), fair_min=d["fair_min"], fair_models=tuple(d["fair_models"]))


def own_votes(cell: dict, k: str, gi: int, extras: dict[str, dict], models: tuple[str, ...]) -> dict[str, bool | None]:
    """One own-group cell's votes by model: the stored judges, plus extra member votes (None = no vote)."""
    v: dict[str, bool | None] = dict(cell.get("by_model", {}))
    for m in models:
        mem = extras.get(m, {}).get("member")
        v[m] = None if mem is None else k in mem[gi]
    return v


def redecide(puzzle: dict, result: dict, extras: dict[str, dict], rule: Rule, limit: int = 50,
             own_ok=None, own_models: tuple[str, ...] = ()) -> dict:
    """{"verdict", "reason", "red_herrings": [board words], "contested_used": n}.

    extras: model -> extra_votes.jsonl row for this puzzle ({"member": [[keys]*4], "fair": [bool]*4}).
    own_ok: optional learned rule for own-group cells, called with own_votes(...) over the judges and
    own_models; replaces "votes >= rule.own_min" (scripts/verifier_weighted.py). The code check still counts.
    """
    if result.get("reason") in ("invalid_board",) or result.get("verdict") == "error" or "columns" not in result:
        return {"verdict": "fail" if result.get("verdict") != "error" else "error", "reason": result.get("reason"), "red_herrings": []}
    keys = board_keys(puzzle)
    intended = intended_partition(puzzle)
    own = [{key(w) for w in g["words"]} for g in puzzle["groups"]]

    ticks: list[set[str]] = []
    live_names: list[str] = []
    proposed: list[set[str]] = []
    rescued = 0
    for col in result["columns"]:
        cells = {key(w): c for w, c in col["cells"].items()}
        if col["kind"] == "intended":
            gi = col["group"]
            t = set()
            for k, c in cells.items():
                if k in own[gi]:
                    if own_ok is not None:
                        ok = own_ok(own_votes(c, k, gi, extras, own_models)) or c.get("code") is not None
                    else:
                        votes = c["votes"] + sum(k in extras.get(m, {}).get("member", [[]] * 4)[gi] for m in rule.extra)
                        ok = votes >= rule.own_min or c.get("code") is not None
                    rescued += ok and not c["ticked"]
                else:
                    ok = c["ticked"]
                if ok:
                    t.add(k)
            ticks.append(t)
            live_names.append(col["name"])
        elif col.get("accepted"):
            proposed.append({k for k, c in cells.items() if c["ticked"]})

    sols = exact_cover.solve(keys, {f"i{i}": t for i, t in enumerate(ticks)}, limit=limit)
    reason = None
    if intended not in sols:
        reason = "intended_fails"
    elif len(sols) > 1:
        reason = "ambiguous"
    adversary_ran = bool(result.get("n_proposals")) or any(c["kind"] == "proposed" for c in result["columns"])
    if reason is None:
        if not adversary_ran and result.get("reason") != "ok":
            reason = "unchecked"  # would pass, but the hidden-group search never ran on it
        elif proposed:
            sols2 = exact_cover.solve(keys, {**{f"i{i}": t for i, t in enumerate(ticks)}, **{f"p{i}": t for i, t in enumerate(proposed)}}, limit=limit)
            if intended not in sols2 or len(sols2) > 1:
                reason = "ambiguous_hidden"
    if reason is None and rule.fair_min is not None:
        votes = [sum(bool(extras.get(m, {}).get("fair", [False] * 4)[gi]) for m in rule.fair_models) for gi in range(4)]
        if min(votes) < rule.fair_min:
            reason = "unfair_group"

    live = ticks + proposed
    show = {key(w): w for w in puzzle["board"]}
    herrings = [show[k] for k in keys if sum(k in t for t in live) >= 2]
    return {"verdict": "pass" if reason is None else "fail", "reason": reason or "ok", "red_herrings": herrings, "rescued_cells": rescued}
