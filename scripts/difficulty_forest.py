"""Does a learned score over richer solver signals predict human difficulty better than the ladder?

    python scripts/difficulty_forest.py

The ladder (scripts/ladder_analysis.py) uses one bit per solver: did it find the group. Each game
also records WHEN a group was found and how often its words appeared in wrong guesses. Per group and
solver model (qwen3b, llama8b, qwen32, llama70), over plays 0-2:
    solve   share of plays that found the group
    turn    mean turn it was found (6 when not found)
    wrong   mean number of wrong guesses that used its words
Predictors of human "found" (OCW: did the team find the group), trained on OCW train walls,
hyper-parameters chosen on validation, reported on test with 95% CIs (resampling walls):
    ladder (chosen)        no training
    logistic / forest      on solve (4), on solve+turn+wrong (12), and on those + the PoC's
                           puzzle features (embeddings, word frequency, verifier votes; 17)
Metrics: AUC for found, Spearman rho with the human level (1 found first .. 4 not found).
Output: outputs/difficulty/forest_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from conngen.difficulty.features import FEATURES  # noqa: E402
from conngen.difficulty.ladder import ladder_tier, load_games, load_ladder  # noqa: E402
from conngen.stats import auc, spearman  # noqa: E402
from ladder_analysis import wall_boot  # noqa: E402

MODELS = ["qwen3b", "llama8b", "qwen32", "llama70"]
PLAYS = {0, 1, 2}  # --plays 6: plays 0-5 (slurm/more_plays.sh writes them to outputs/solver/ocw6)


def solver_signals(games: list[dict]) -> list[dict]:
    out = [dict() for _ in range(4)]
    for m in MODELS:
        gs = [g for g in games if g["model"] == m and g["play"] in PLAYS]
        for gi in range(4):
            if not gs:
                continue
            st = [next((x for x in g["groups"] if x["group"] == gi), None) for g in gs]
            st = [x for x in st if x is not None]
            if not st:
                continue
            found = [bool(x["found"]) and not x.get("auto") for x in st]
            out[gi][f"solve_{m}"] = float(np.mean(found))
            out[gi][f"turn_{m}"] = float(np.mean([x["found_turn"] if f else 6 for x, f in zip(st, found)]))
            out[gi][f"wrong_{m}"] = float(np.mean([x.get("in_wrong_guesses", 0) for x in st]))
    return out


def main() -> None:
    import argparse

    global PLAYS
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="ocw", help="solver run under outputs/solver/ (ocw6: with plays 3-5)")
    ap.add_argument("--plays", type=int, default=3)
    args = ap.parse_args()
    PLAYS = set(range(args.plays))
    games = load_games(args.games)
    sig = {wid: solver_signals(gs) for wid, gs in games.items()}
    ladder = load_ladder()
    rows = []
    for l in (ROOT / "outputs" / "difficulty" / "groups.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["found"] is None or r["wall"] not in sig:
            continue
        s = sig[r["wall"]][r["group"]]
        if len(s) < 3 * len(MODELS):
            continue
        rows.append({**r, **s, "tier": ladder_tier(s, ladder)})  # tier over the same plays
    split = {k: [r for r in rows if r["split"] == k] for k in ("train", "validation", "test")}
    print(f"groups with labels and all solver plays: " + ", ".join(f"{k} {len(v)}" for k, v in split.items()))

    sets = {
        "solve (4)": [f"solve_{m}" for m in MODELS],
        "solve+turn+wrong (12)": [f"{p}_{m}" for m in MODELS for p in ("solve", "turn", "wrong")],
        "+ puzzle features (29)": [f"{p}_{m}" for m in MODELS for p in ("solve", "turn", "wrong")] + FEATURES,
    }

    def xy(rs, feats):
        return np.array([[r.get(f, 0.0) or 0.0 for f in feats] for r in rs]), np.array([r["found"] for r in rs])

    def evaluate(rs, score) -> dict:
        lv = [(s, r["level"]) for s, r in zip(score, rs) if r["level"] is not None]
        tagged = [{**r, "_s": s} for s, r in zip(score, rs)]
        return {
            "auc": auc([r["found"] for r in rs], list(score)),
            "auc_ci95": wall_boot(tagged, lambda t: auc([r["found"] for r in t], [r["_s"] for r in t])),
            "rho_level": spearman([-s for s, _ in lv], [l for _, l in lv]),
            "rho_level_ci95": wall_boot([r for r in tagged if r["level"] is not None],
                                        lambda t: spearman([-r["_s"] for r in t], [r["level"] for r in t])),
        }

    report: dict = {"ladder": ladder.label, "groups": {k: len(v) for k, v in split.items()}, "test": {}}
    scores: dict[str, list[float]] = {"ladder (chosen, no training)": [-r["tier"] for r in split["test"]]}
    report["test"]["ladder (chosen, no training)"] = evaluate(split["test"], scores["ladder (chosen, no training)"])
    for fname, feats in sets.items():
        Xtr, ytr = xy(split["train"], feats)
        Xva, yva = xy(split["validation"], feats)
        Xte, _ = xy(split["test"], feats)
        best = None
        for C in (0.01, 0.1, 1.0):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(Xtr, ytr)
            a = auc(list(yva), list(m.predict_proba(Xva)[:, 1]))
            best = max(best or (a, m, C), (a, m, C), key=lambda t: t[0])
        scores[f"logistic, {fname}"] = m_pred(best[1], Xte)
        report["test"][f"logistic, {fname}"] = {**evaluate(split["test"], scores[f"logistic, {fname}"]), "val_auc": best[0], "C": best[2]}
        best = None
        for depth in (2, 3, 5, 8):
            for leaf in (5, 20):
                m = RandomForestClassifier(n_estimators=500, max_depth=depth, min_samples_leaf=leaf, random_state=0, n_jobs=-1).fit(Xtr, ytr)
                a = auc(list(yva), list(m.predict_proba(Xva)[:, 1]))
                best = max(best or (a, m, (depth, leaf)), (a, m, (depth, leaf)), key=lambda t: t[0])
        scores[f"forest, {fname}"] = m_pred(best[1], Xte)
        report["test"][f"forest, {fname}"] = {**evaluate(split["test"], scores[f"forest, {fname}"]), "val_auc": best[0], "depth_leaf": best[2]}

    print(f"\nOCW test ({len(split['test'])} groups){'':12} {'AUC found':>22} {'rho level':>24}")
    for k, v in report["test"].items():
        print(f"{k:38} {v['auc']:.3f} [{v['auc_ci95'][0]:.3f} {v['auc_ci95'][1]:.3f}]   {v['rho_level']:.3f} [{v['rho_level_ci95'][0]:.3f} {v['rho_level_ci95'][1]:.3f}]")
    # Paired difference vs the ladder (same resampled walls for both), for the model best on VALIDATION.
    best_name = max((k for k in report["test"] if "val_auc" in report["test"][k]), key=lambda k: report["test"][k]["val_auc"])
    tagged = [{**r, "_a": a, "_b": b} for r, a, b in zip(split["test"], scores[best_name], scores["ladder (chosen, no training)"])]
    d_auc = wall_boot(tagged, lambda t: auc([r["found"] for r in t], [r["_a"] for r in t]) - auc([r["found"] for r in t], [r["_b"] for r in t]))
    lv = [r for r in tagged if r["level"] is not None]
    d_rho = wall_boot(lv, lambda t: spearman([-r["_a"] for r in t], [r["level"] for r in t]) - spearman([-r["_b"] for r in t], [r["level"] for r in t]))
    report["best_on_validation"] = {"model": best_name, "auc_minus_ladder_ci95": d_auc, "rho_minus_ladder_ci95": d_rho}
    print(f"\nbest on validation: {best_name}; vs ladder on test, paired 95% CI: AUC diff [{d_auc[0]:+.3f} {d_auc[1]:+.3f}]  rho diff [{d_rho[0]:+.3f} {d_rho[1]:+.3f}]")
    report["games"], report["plays"] = args.games, args.plays
    dest = ROOT / "outputs" / "difficulty" / ("forest_report.json" if args.plays == 3 else f"forest_report_{args.plays}plays.json")
    dest.write_text(json.dumps(report, indent=2))
    print(f"\n-> {dest.relative_to(ROOT)}")


def m_pred(model, X) -> list[float]:
    return list(model.predict_proba(X)[:, 1])


if __name__ == "__main__":
    main()
