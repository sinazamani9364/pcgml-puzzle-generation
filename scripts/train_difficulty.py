#!/usr/bin/env python
"""Fit the difficulty model on OCW human performance and report held-out quality.

    python scripts/train_difficulty.py

Inputs:  data/processed/ocw.jsonl, outputs/verifier/ocw_{train,validation,test}/results.jsonl
Outputs: outputs/difficulty/
  groups.jsonl   one row per OCW group: split, labels, features, predicted p, tier
  model.json     the fitted model (numpy-only scoring, see conngen.difficulty.model)
  report.json    AUC / Brier on validation and test, per feature set, with bootstrap CIs

Train on train, choose C (and logistic vs boosted trees) on validation, report on test.
Feature sets: the embedding proxy (within-group similarity, as in Merino et al.), all embedding
features (incl. the greedy embedding solver), and all features.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.features import (  # noqa: E402
    FEATURES,
    SOLVER_FEATURES,
    MPNetEmbedder,
    group_features,
    human_labels,
    solver_features,
)
from conngen.difficulty.model import fit, set_tier_cuts  # noqa: E402

log = logging.getLogger("train_difficulty")
OUT = ROOT / "outputs" / "difficulty"
SPLITS = ("train", "validation", "test")

FEATURE_SETS = {
    "embedding_proxy": ["emb_intra"],
    "embedding_all": ["emb_intra", "emb_margin", "emb_conn", "emb_solver_found"],
    "no_verifier": [f for f in FEATURES if f.startswith(("emb_", "zipf", "multiword", "type_"))],
    "all": FEATURES,
}
SOLVER_RESULTS = ROOT / "outputs" / "solver" / "ocw" / "results.jsonl"  # scripts/run_solver.py --name ocw


def load_games() -> dict[str, list[dict]]:
    """Solver-ladder games per wall id (latest line wins per game); {} if not run yet."""
    if not SOLVER_RESULTS.exists():
        return {}
    games: dict[tuple, dict] = {}
    for line in SOLVER_RESULTS.read_text().splitlines():
        r = json.loads(line)
        games[(r["id"], r["model"], r["play"])] = r
    by_wall: dict[str, list[dict]] = {}
    for (wid, _, _), r in games.items():
        if "error" not in r:
            by_wall.setdefault(wid, []).append(r)
    return by_wall


def load_rows(embed, games: dict[str, list[dict]]) -> list[dict]:
    walls = [json.loads(l) for l in (ROOT / "data" / "processed" / "ocw.jsonl").read_text().splitlines()]
    results = {}
    for s in SPLITS:
        path = ROOT / "outputs" / "verifier" / f"ocw_{s}" / "results.jsonl"
        for line in path.read_text().splitlines():
            r = json.loads(line)
            results[r["id"]] = r  # later lines win
    rows = []
    for i, w in enumerate(walls, 1):
        r = results.get(w["id"])
        feats = group_features(w, r, embed)
        if games:
            feats = [{**f, **sf} for f, sf in zip(feats, solver_features(games.get(w["id"], []), len(w["groups"])))]
        for gi, (g, f, lab) in enumerate(zip(w["groups"], feats, human_labels(w))):
            rows.append(
                {
                    "wall": w["id"],
                    "split": w["split"],
                    "group": gi,
                    "connection": g["connection"],
                    "words": g["words"],
                    "verdict": (r or {}).get("reason"),
                    **lab,
                    **f,
                }
            )
        if i % 100 == 0:
            log.info("features: %d/%d walls", i, len(walls))
    return rows


def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def boot_ci(rows: list[dict], p: np.ndarray, n: int = 1000, seed: int = 0) -> list[float]:
    """95% CI of AUC, resampling walls (groups of one wall are not independent)."""
    rng = np.random.default_rng(seed)
    walls = sorted({r["wall"] for r in rows})
    idx_by_wall: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        idx_by_wall.setdefault(r["wall"], []).append(i)
    y = np.array([r["found"] for r in rows])
    vals = []
    for _ in range(n):
        idx = np.concatenate([idx_by_wall[w] for w in rng.choice(walls, size=len(walls))])
        if len(set(y[idx])) == 2:
            vals.append(auc(y[idx], p[idx]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    games = load_games()
    if games:
        FEATURE_SETS["solver_only"] = SOLVER_FEATURES
        FEATURE_SETS["all"] = FEATURES + SOLVER_FEATURES
        log.info("solver ladder results for %d walls (%s)", len(games), SOLVER_RESULTS)
    else:
        log.info("no solver results at %s: fitting without solver features", SOLVER_RESULTS)
    rows = load_rows(MPNetEmbedder(), games)
    log.info("features for %d groups in %.0fs", len(rows), time.time() - t)

    lab = {s: [r for r in rows if r["split"] == s and r["found"] is not None] for s in SPLITS}
    y = {s: [r["found"] for r in lab[s]] for s in SPLITS}
    report: dict = {
        "n_groups": {s: len(lab[s]) for s in SPLITS},
        "found_rate": {s: float(np.mean(y[s])) for s in SPLITS},
        "feature_sets": {},
    }

    best_all = None
    for name, feats in FEATURE_SETS.items():
        # Choose C on validation.
        cands = [(auc(y["validation"], (m := fit(lab["train"], y["train"], feats, C)).predict(lab["validation"])), C, m) for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
        val_auc, C, m = max(cands, key=lambda c: c[0])
        p_test = m.predict(lab["test"])
        entry = {
            "features": feats,
            "C": C,
            "val_auc": val_auc,
            "test_auc": auc(y["test"], p_test),
            "test_auc_ci95": boot_ci(lab["test"], p_test),
            "test_brier": brier(y["test"], p_test),
        }
        report["feature_sets"][name] = entry
        log.info("%-16s C=%-5g val AUC %.3f  test AUC %.3f %s  Brier %.3f", name, C, val_auc, entry["test_auc"], [round(v, 3) for v in entry["test_auc_ci95"]], entry["test_brier"])
        if name == "all":
            best_all = m

    # Proposal decision: boosted trees only if validation AUC improves by > 0.02.
    from sklearn.ensemble import HistGradientBoostingClassifier

    def X(rs):
        return np.array([[r.get(f, np.nan) for f in FEATURE_SETS["all"]] for r in rs], dtype=float)

    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0).fit(X(lab["train"]), y["train"])
    gb_val = auc(y["validation"], gb.predict_proba(X(lab["validation"]))[:, 1])
    report["boosted_trees"] = {
        "val_auc": gb_val,
        "test_auc": auc(y["test"], gb.predict_proba(X(lab["test"]))[:, 1]),
        "chosen": gb_val > report["feature_sets"]["all"]["val_auc"] + 0.02,
    }
    log.info("boosted trees     val AUC %.3f (chosen: %s)", gb_val, report["boosted_trees"]["chosen"])

    # Brier of a constant (train base rate) for reference.
    base = np.full(len(y["test"]), np.mean(y["train"]))
    report["test_brier_base_rate"] = brier(y["test"], base)

    model = best_all
    set_tier_cuts(model, [r for r in rows if r["split"] == "train"])
    model.save(OUT / "model.json")
    report["tier_cuts"] = model.cuts
    report["coefficients"] = dict(sorted(zip(model.features, model.coef), key=lambda kv: -abs(kv[1])))

    # Score every group; check the tiers against human solve order on test.
    p_all = model.predict(rows)
    for r, p in zip(rows, p_all):
        r["p_found"] = float(p)
        r["tier"] = int(model.tier(p))
    from scipy.stats import spearmanr

    test_lv = [r for r in rows if r["split"] == "test" and r["level"] is not None]
    rho = spearmanr([r["tier"] for r in test_lv], [r["level"] for r in test_lv])
    report["test_tier_vs_human_level_spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": len(test_lv)}
    tiers = {}
    for t in (1, 2, 3, 4):
        g = [r for r in lab["test"] if r["tier"] == t]
        tiers[f"T{t}"] = {"n": len(g), "human_found_rate": float(np.mean([r["found"] for r in g])) if g else None}
    report["test_found_rate_by_tier"] = tiers
    log.info("test found rate by predicted tier: %s", {k: (v["n"], round(v["human_found_rate"], 3)) for k, v in tiers.items()})
    log.info("test tier vs human level: Spearman %.3f (p=%.2g, n=%d)", rho.statistic, rho.pvalue, len(test_lv))

    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    with open(OUT / "groups.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}, ensure_ascii=False) + "\n")
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
