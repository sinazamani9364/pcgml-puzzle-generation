"""Score generated puzzles with the fitted difficulty model: P(found) and tier per group.

    python scripts/score_difficulty.py --name seed1

Inputs:  outputs/generated/<name>.jsonl, outputs/verifier/<name>/results.jsonl,
         outputs/solver/<name>/results.jsonl (optional), outputs/difficulty/model.json
Output:  outputs/difficulty/<name>_scored.jsonl: every puzzle that PASSED the verifier, with
         per-group "p_found" and "tier" (1 easiest .. 4 hardest), the puzzle's red-herring count
         and misdirection level (proposal: none 0, low 1-2, high 3+), and the features used.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.features import MPNetEmbedder, group_features, solver_features  # noqa: E402
from conngen.difficulty.model import DifficultyModel  # noqa: E402


def latest(path: Path, key) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[key(r)] = r
    return out


def misdirection(n_herrings: int) -> str:
    return "none" if n_herrings == 0 else "low" if n_herrings <= 2 else "high"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--input", type=Path, default=None, help="default: outputs/generated/<name>.jsonl")
    ap.add_argument("--model", type=Path, default=ROOT / "outputs" / "difficulty" / "model.json")
    args = ap.parse_args()

    model = DifficultyModel.load(args.model)
    puzzles = [json.loads(l) for l in (args.input or ROOT / "outputs" / "generated" / f"{args.name}.jsonl").read_text().splitlines()]
    results = latest(ROOT / "outputs" / "verifier" / args.name / "results.jsonl", lambda r: r["id"])
    games = latest(ROOT / "outputs" / "solver" / args.name / "results.jsonl", lambda r: (r["id"], r["model"], r["play"]))
    by_puzzle: dict[str, list[dict]] = {}
    for (pid, _, _), g in games.items():
        if "error" not in g:
            by_puzzle.setdefault(pid, []).append(g)

    embed = MPNetEmbedder()
    out_path = ROOT / "outputs" / "difficulty" / f"{args.name}_scored.jsonl"
    tiers: Counter = Counter()
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for p in puzzles:
            r = results.get(p["id"])
            if not r or r["verdict"] != "pass":
                continue
            feats = group_features(p, r, embed)
            if any(fe.startswith("solve_") for fe in model.features):
                feats = [{**a, **b} for a, b in zip(feats, solver_features(by_puzzle.get(p["id"], []), 4))]
            probs = model.predict(feats)
            groups = []
            for g, fe, pr in zip(p["groups"], feats, probs):
                t = model.tier(float(pr))
                tiers[t] += 1
                groups.append({**g, "p_found": float(pr), "tier": t,
                               "features": {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in fe.items()}})
            nh = len(r.get("red_herrings", []))
            f.write(json.dumps({**p, "groups": groups, "n_red_herrings": nh, "misdirection": misdirection(nh),
                                "n_false_groups": len(r.get("false_groups", []))}, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"scored_puzzles": n, "tier_counts": {f"T{k}": v for k, v in sorted(tiers.items())}, "out": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
