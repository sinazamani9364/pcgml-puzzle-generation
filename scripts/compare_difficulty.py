"""Does a fitted difficulty model beat the raw solver ladder at predicting human play on OCW?

    python scripts/compare_difficulty.py

Input:  outputs/difficulty/groups.jsonl (scripts/train_difficulty.py: features, human labels and
        the logistic model's p_found for every OCW group)
Output: outputs/difficulty/measure_comparison.json

Measures, each scored by AUC for "a human team found the group" on the OCW test split (95% CI by
resampling walls):
  logistic_all    the PoC difficulty model (23 features, incl. solver features)
  solve_rate      share of all 9 solver plays that guessed the group (no fitting)
  ladder_tier     first rung that guesses the group (conngen.difficulty.ladder; no fitting)
  forest_all      random forest on all 23 features (depth / leaf size chosen on validation)
  forest_solver   random forest on the 6 solver features
Also: human find rate and human solve order per ladder tier.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.features import FEATURES, SOLVER_FEATURES  # noqa: E402
from conngen.difficulty.ladder import ladder_tier  # noqa: E402

OUT = ROOT / "outputs" / "difficulty"


def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def boot_ci(rows: list[dict], p: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """95% CI of AUC, resampling walls (groups of one wall are not independent)."""
    rng = np.random.default_rng(seed)
    idx_by_wall: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        idx_by_wall.setdefault(r["wall"], []).append(i)
    walls = sorted(idx_by_wall)
    y = np.array([r["found"] for r in rows])
    vals = []
    for _ in range(n):
        idx = np.concatenate([idx_by_wall[w] for w in rng.choice(walls, size=len(walls))])
        if len(set(y[idx])) == 2:
            vals.append(auc(y[idx], p[idx]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def matrix(rows: list[dict], feats: list[str]) -> np.ndarray:
    return np.array([[np.nan if r.get(f) is None else r[f] for f in feats] for r in rows], dtype=float)


def forest(train, val, feats):
    """Random forest with depth / leaf size chosen on validation AUC; NaNs -> train medians."""
    from sklearn.ensemble import RandomForestClassifier

    med = np.nanmedian(matrix(train, feats), axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def X(rs):
        m = matrix(rs, feats)
        return np.where(np.isnan(m), med, m)

    y = lambda rs: [r["found"] for r in rs]  # noqa: E731
    best = None
    for depth in (3, 5, 8, None):
        for leaf in (5, 20, 50):
            m = RandomForestClassifier(500, max_depth=depth, min_samples_leaf=leaf, random_state=0, n_jobs=-1)
            m.fit(X(train), y(train))
            v = auc(y(val), m.predict_proba(X(val))[:, 1])
            if best is None or v > best[0]:
                best = (v, depth, leaf, m)
    v, depth, leaf, m = best
    return (lambda rs: m.predict_proba(X(rs))[:, 1]), {"val_auc": v, "max_depth": depth, "min_samples_leaf": leaf}


def main() -> None:
    from scipy.stats import spearmanr

    rows = [json.loads(l) for l in (OUT / "groups.jsonl").read_text().splitlines()]
    for r in rows:
        r["ladder_tier"] = ladder_tier(r)
    lab = [r for r in rows if r["found"] is not None and r["ladder_tier"] is not None]
    split = {s: [r for r in lab if r["split"] == s] for s in ("train", "validation", "test")}
    test = split["test"]
    y_test = [r["found"] for r in test]

    # Higher score = more likely found (easier), so tiers and failure rates enter negated.
    scores: dict[str, tuple[np.ndarray, dict]] = {
        "logistic_all": (np.array([r["p_found"] for r in test]), {"note": "PoC difficulty model (outputs/difficulty/model.json)"}),
        "solve_rate": (np.array([r["solve_mean"] for r in test]), {"note": "share of 9 solver plays that guessed the group"}),
        "ladder_tier": (-np.array([r["ladder_tier"] for r in test], dtype=float), {"note": "first rung that guesses the group"}),
    }
    for name, feats in (("forest_all", FEATURES + SOLVER_FEATURES), ("forest_solver", SOLVER_FEATURES)):
        predict, info = forest(split["train"], split["validation"], feats)
        scores[name] = (predict(test), {**info, "features": len(feats)})

    report: dict = {"n_test_groups": len(test), "test_found_rate": float(np.mean(y_test)), "measures": {}}
    for name, (p, info) in scores.items():
        report["measures"][name] = {"test_auc": auc(y_test, p), "test_auc_ci95": boot_ci(test, p), **info}

    per_tier = {}
    for t in (1, 2, 3, 4):
        g = [r for r in lab if r["ladder_tier"] == t]
        per_tier[f"T{t}"] = {"groups": len(g), "share": len(g) / len(lab), "human_found_rate": float(np.mean([r["found"] for r in g]))}
    report["ocw_by_ladder_tier"] = per_tier
    lv = [r for r in lab if r["level"] is not None]
    rho = spearmanr([r["ladder_tier"] for r in lv], [r["level"] for r in lv])
    report["ladder_tier_vs_human_solve_order"] = {"spearman_rho": float(rho.statistic), "p": float(rho.pvalue), "groups": len(lv)}

    (OUT / "measure_comparison.json").write_text(json.dumps(report, indent=2))
    print(f"OCW test: {len(test)} groups, human found rate {report['test_found_rate']:.2f}")
    for name, m in report["measures"].items():
        lo, hi = m["test_auc_ci95"]
        print(f"  {name:<14} AUC {m['test_auc']:.3f}  [{lo:.3f}, {hi:.3f}]")
    for t, d in per_tier.items():
        print(f"  {t}: {d['groups']:>5} groups ({d['share']:.0%}), humans found {d['human_found_rate']:.2f}")
    r = report["ladder_tier_vs_human_solve_order"]
    print(f"  ladder tier vs human solve order: rho {r['spearman_rho']:.3f} (p {r['p']:.2g}, {r['groups']} groups)")


if __name__ == "__main__":
    main()
