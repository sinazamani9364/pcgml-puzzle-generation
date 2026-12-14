"""Do requested tiers still order difficulty for solvers that selection never saw?

    python scripts/heldout_check.py [--boot 2000]

Selection (best of K) and composition choose boards with the ladder's solvers, and the main evaluation
(scripts/final_comparison.py) grades them with the same solvers on fresh plays. That rules out play
noise, not solver-specific quirks. Here gemma27 and mistral24 (verifier judges, not ladder rungs;
slurm/fixes.sh, part B) play the same boards. Per group: held-out difficulty = 1 - share of their plays
(ids 0-2) in which the group was guessed. Per method: Spearman rho between requested tier and that
difficulty, mean solve rate per requested tier, 95% bootstrap CIs over puzzles, and paired differences
against the stage-2 one-sample row (same requests).
Output: outputs/final/heldout.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.features import solver_features  # noqa: E402
from conngen.difficulty.ladder import load_games  # noqa: E402
from conngen.sets import read_jsonl  # noqa: E402
from conngen.stats import spearman  # noqa: E402

HELD = ["gemma27", "mistral24"]
PLAYS = {0, 1, 2}
SPEC = [  # label, boards, solver run
    ("stage 2, 1 sample", "final_gen2_first", "final_gen2"),
    ("stage 2, best of K", "final_gen2_selected", "final_gen2"),
    ("stage 2, composed", "final_gen2_comp_selected", "final_gen2_comp"),
    ("stage 3, 1 sample", "final3_gen3_first", "final3_gen3"),
    ("stage 3, best of K", "final3_gen3_selected", "final3_gen3"),
    ("stage 3, composed", "final3_gen3_comp_selected", "final3_gen3_comp"),
    ("stage 2, best of K, weighted", "final_gen2_selected_w", "final_gen2"),
    ("stage 2, composed, weighted", "final_gen2_comp_selected_w", "final_gen2_comp"),
    ("stage 3, best of K, weighted", "final3_gen3_selected_w", "final3_gen3"),
    ("stage 3, composed, weighted", "final3_gen3_comp_selected_w", "final3_gen3_comp"),
]


def per_request(boards: str, run: str) -> dict[int, tuple[list[int], list[float]]]:
    games = load_games(run)
    out = {}
    for p in read_jsonl(ROOT / "outputs" / "generated" / f"{boards}.jsonl"):
        gs = [g for g in games.get(p["id"], []) if g["play"] in PLAYS and g["model"] in HELD]
        if {g["model"] for g in gs} != set(HELD):
            continue
        feats = solver_features(gs, 4, HELD)
        out[p["request_idx"]] = ([g["requested_tier"] for g in p["groups"]], [1 - f["solve_mean"] for f in feats])
    return out


def stats(pz: list) -> dict:
    r = np.array([x for a, _ in pz for x in a])
    d = np.array([x for _, b in pz for x in b])
    return {"rho": spearman(r, d), "solve_rate_by_requested": {f"T{t}": float(1 - d[r == t].mean()) for t in (1, 2, 3, 4) if (r == t).any()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows, data = [], {}
    for label, boards, run in SPEC:
        if not (ROOT / "outputs" / "generated" / f"{boards}.jsonl").exists():
            continue
        pr = per_request(boards, run)
        if not pr:
            print(f"{label:22} (no held-out plays)")
            continue
        data[label] = pr
        pz = list(pr.values())
        draws = [stats([pz[i] for i in rng.integers(0, len(pz), len(pz))])["rho"] for _ in range(args.boot)]
        s = stats(pz)
        row = {"label": label, "boards": boards, "puzzles": len(pz), **s, "rho_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
        rows.append(row)
        sr = "  ".join(f"{k} {v:.2f}" for k, v in s["solve_rate_by_requested"].items())
        print(f"{label:22} n={len(pz):3}  rho {s['rho']:.3f} [{row['rho_ci95'][0]:.2f},{row['rho_ci95'][1]:.2f}]   solve rate by requested tier: {sr}")

    paired, ref = [], "stage 2, 1 sample"
    for label, pr in data.items():
        if label == ref or ref not in data:
            continue
        common = sorted(set(pr) & set(data[ref]))
        a, b = data[ref], pr
        diff = lambda ix: stats([b[i] for i in ix])["rho"] - stats([a[i] for i in ix])["rho"]  # noqa: E731
        draws = [diff([common[i] for i in rng.integers(0, len(common), len(common))]) for _ in range(args.boot)]
        d = {"label": label, "vs": ref, "common_requests": len(common), "drho": diff(common),
             "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
        paired.append(d)
        print(f"  paired vs {ref}: {label:22} n={len(common):3}  drho {d['drho']:+.3f} [{d['ci95'][0]:+.2f},{d['ci95'][1]:+.2f}]")

    out = ROOT / "outputs" / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout.json").write_text(json.dumps({"held_out_solvers": HELD, "plays": sorted(PLAYS), "rows": rows, "paired": paired}, indent=2))
    print("-> outputs/final/heldout.json")


if __name__ == "__main__":
    main()
