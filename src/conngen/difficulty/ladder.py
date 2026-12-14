"""Group difficulty read straight off the solver ladder (replaces the logistic difficulty model).

A ladder is a list of rungs, easiest first; each rung is one or more solver models. A group's
tier is the first rung where some model guesses it in at least `min_share` of its plays; a group
no rung finds gets the last tier (len(rungs) + 1). The PoC ladder:

    T1  qwen3b finds it          (easiest)
    T2  llama8b, not qwen3b
    T3  qwen32 only
    T4  no solver finds it       (hardest)

Input is one group's solver features (features.solver_features: solve_<model> = share of that
model's plays that guessed the group). scripts/ladder_analysis.py compares ladders on OCW human
play and writes the chosen one to outputs/difficulty/ladder.json (load_ladder()).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LADDER_PATH = ROOT / "outputs" / "difficulty" / "ladder.json"


@dataclass(frozen=True)
class Ladder:
    rungs: tuple[tuple[str, ...], ...] = (("qwen3b",), ("llama8b",), ("qwen32",))
    min_share: float = 1e-9  # > 0: found in at least one play

    @property
    def models(self) -> list[str]:
        return [m for r in self.rungs for m in r]

    @property
    def label(self) -> str:
        s = " < ".join("+".join(r) for r in self.rungs) + " < none"
        return s + ("" if self.min_share < 0.01 else f"  (found in >= {self.min_share:.0%} of plays)")

    def save(self, path: Path = LADDER_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))


POC = Ladder()


def load_ladder(path: Path = LADDER_PATH) -> Ladder:
    """The chosen ladder (scripts/ladder_analysis.py), or the PoC ladder if none was chosen yet."""
    if not path.exists():
        return POC
    d = json.loads(path.read_text())
    return Ladder(rungs=tuple(tuple(r) for r in d["rungs"]), min_share=d["min_share"])


def load_games(name: str, suffix: str = "") -> dict[str, list[dict]]:
    """Solver games per puzzle id from outputs/solver/<name> (and <name><suffix>), latest per game,
    errors dropped."""
    latest: dict[tuple, dict] = {}
    for n in dict.fromkeys([name, f"{name}{suffix}"]):
        from conngen.sets import read_jsonl

        for r in read_jsonl(ROOT / "outputs" / "solver" / n / "results.jsonl"):
            latest[(r["id"], r["model"], r["play"])] = r
    out: dict[str, list[dict]] = {}
    for (pid, _, _), r in latest.items():
        if "error" not in r:
            out.setdefault(pid, []).append(r)
    return out


def group_tiers(games: list[dict], ladder: Ladder, plays: set[int] | None = None) -> list[tuple[int | None, float]]:
    """(tier, solve rate over the ladder's models) per group of one puzzle; plays: only these play ids."""
    from conngen.difficulty.features import solver_features

    gs = [g for g in games if plays is None or g["play"] in plays]
    feats = solver_features(gs, 4, ladder.models)
    return [(ladder_tier(f, ladder), f.get("solve_mean", float("nan"))) for f in feats]


def ladder_tier(features: dict, ladder: Ladder = POC) -> int | None:
    """1 (easiest) .. len(rungs) + 1 (hardest); None if any rung's model has no plays."""
    shares = [[features.get(f"solve_{m}") for m in rung] for rung in ladder.rungs]
    if any(s is None or s != s for rung in shares for s in rung):  # missing or NaN
        return None
    for tier, rung in enumerate(shares, 1):
        if max(rung) >= ladder.min_share:
            return tier
    return len(ladder.rungs) + 1
