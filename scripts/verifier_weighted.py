"""Reliability-weighted judge votes: learn how much each judge's vote is worth, instead of counting.

    python scripts/verifier_weighted.py

The count rules (scripts/verifier_rules.py) treat every judge alike: a word joins its own group
when >= k of the judges say it fits. Here a logistic regression over the four judges' votes on an
own-group cell (qwen32, gemma27, mistral24 + llama70; yes = +1, no = -1, no vote = 0) gives a score
per cell, and a word joins its group when the score clears a threshold. Everything else in the
decision (other groups' columns, hidden-group search, exact cover) is unchanged
(conngen.verifier.redecide own_ok).

Cell labels: every own-group word of an OCW wall belongs (1); in a perturbed wall the planted word(s)
do not (0) and the rest do (1). Weights AND threshold are fitted on validation (OCW validation walls +
their perturbations, same criterion as verifier_rules.py: lowest false reject + missed); test is
reported once. No model calls: all votes are stored.
Output: outputs/verifier/weighted_report.json (weights, threshold, val/test rates, test trade-off
curve, and the count rules on the same walls for comparison).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from conngen.puzzle import key  # noqa: E402
from conngen.sets import puzzles, results  # noqa: E402
from conngen.verifier.redecide import CURRENT, Rule, load_rule, own_votes, redecide  # noqa: E402
from verifier_rules import load_extras  # noqa: E402

MODELS = ("qwen32", "gemma27", "mistral24", "llama70")
EXTRA = ("llama70",)


def walls(split: str) -> list[tuple[dict, dict, dict, set[str], bool]]:
    """(puzzle, result, extras, intruder keys, is_perturbed) for the split's OCW + perturbed walls."""
    ocw_all = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "processed" / "ocw.jsonl").read_text().splitlines()}
    out = []
    for name in (f"ocw_{split}", "perturb"):
        ps, res, ex = puzzles(name), results(name), load_extras(name)
        for pid, r in res.items():
            p = ps.get(pid)
            if not p or p.get("split") != split or r.get("verdict") == "error" or "columns" not in r:
                continue
            if name != "perturb" and r.get("reason") == "invalid_board":
                continue
            intr: set[str] = set()
            if name == "perturb":
                orig = ocw_all[p["wall"]]
                for g, og in zip(p["groups"], orig["groups"]):
                    intr |= {key(w) for w in g["words"]} - {key(w) for w in og["words"]}
            out.append((p, r, ex.get(pid, {}), intr, name == "perturb"))
    return out


def x_of(v: dict) -> list[float]:
    return [0.0 if v.get(m) is None else (1.0 if v[m] else -1.0) for m in MODELS]


def cells(ws) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for p, r, ex, intr, _ in ws:
        own = [{key(w) for w in g["words"]} for g in p["groups"]]
        for col in r["columns"]:
            if col["kind"] != "intended":
                continue
            gi = col["group"]
            for w, c in col["cells"].items():
                k = key(w)
                if k in own[gi]:
                    X.append(x_of(own_votes(c, k, gi, ex, EXTRA)))
                    y.append(0 if k in intr else 1)
    return np.array(X), np.array(y)


def rates(ws, rule: Rule, own_ok=None) -> dict:
    fr = [0, 0]
    ms = [0, 0]
    for p, r, ex, _, pert in ws:
        d = redecide(p, r, ex, rule, own_ok=own_ok, own_models=EXTRA)
        if pert:
            ms[0] += d["verdict"] == "pass"
            ms[1] += 1
        else:
            fr[0] += d["verdict"] == "fail"
            fr[1] += 1
    return {"false_reject": fr[0] / fr[1], "missed": ms[0] / ms[1], "ocw_walls": fr[1], "perturbed": ms[1]}


def main() -> None:
    val, test = walls("validation"), walls("test")
    Xv, yv = cells(val)
    lr = LogisticRegression(class_weight="balanced", C=1.0).fit(Xv, yv)
    w, b = lr.coef_[0], lr.intercept_[0]
    print(f"validation cells: {len(yv)} ({(yv == 0).sum()} planted)")
    print("judge weights (higher = vote moves the decision more): " + "  ".join(f"{m} {x:.2f}" for m, x in zip(MODELS, w)))

    def ok_at(t: float):
        return lambda v: float(np.dot(w, x_of(v)) + b) >= t

    # Candidate thresholds: every distinct validation cell score (the decision only changes there).
    scores = np.unique(np.round(Xv @ w + b, 6))
    grid = np.concatenate([[scores.min() - 1], (scores[:-1] + scores[1:]) / 2, [scores.max() + 1]])
    sweep = [(t, rates(val, CURRENT, ok_at(t))) for t in grid]
    t_best, v_best = min(sweep, key=lambda tv: (tv[1]["false_reject"] + tv[1]["missed"], tv[1]["missed"]))

    count_rules = {"PoC (own>=2 of 3)": CURRENT, "chosen count rule (" + load_rule().label + ")": load_rule()}
    print(f"\n{'':38} {'val FR':>7} {'missed':>7}   {'test FR':>7} {'missed':>7}")
    report: dict = {"models": MODELS, "weights": dict(zip(MODELS, map(float, w))), "intercept": float(b), "threshold": float(t_best), "rules": {}}
    for label, rule in count_rules.items():
        v, t = rates(val, rule), rates(test, rule)
        report["rules"][label] = {"validation": v, "test": t}
        print(f"{label:38} {v['false_reject']:7.1%} {v['missed']:7.1%}   {t['false_reject']:7.1%} {t['missed']:7.1%}")
    t_w = rates(test, CURRENT, ok_at(t_best))
    report["rules"]["weighted"] = {"validation": v_best, "test": t_w}
    print(f"{'reliability-weighted':38} {v_best['false_reject']:7.1%} {v_best['missed']:7.1%}   {t_w['false_reject']:7.1%} {t_w['missed']:7.1%}")
    print(f"  (test: {t_w['ocw_walls']} OCW walls, {t_w['perturbed']} perturbed)")

    # Test trade-off curve (for a figure only; the operating point above was fixed on validation).
    curve = [{"threshold": float(t), **rates(test, CURRENT, ok_at(t))} for t in grid]
    report["test_curve"] = curve
    report["count_rule_grid_test"] = {}
    for own_min in (1, 2, 3, 4):
        for extra in ((), EXTRA):
            if own_min > 3 + len(extra):
                continue
            rule = Rule(own_min=own_min, extra=extra)
            report["count_rule_grid_test"][rule.label] = rates(test, rule)
    dest = ROOT / "outputs" / "verifier" / "weighted_report.json"
    dest.write_text(json.dumps(report, indent=2))
    print(f"\n-> {dest.relative_to(ROOT)}")


if __name__ == "__main__" and "--ci" not in sys.argv:
    main()


def paired_ci(n_boot: int = 2000, seed: int = 0) -> None:
    """Paired 95% CIs (resampling original OCW walls; a perturbed wall goes with its source wall) for
    test (false reject + missed) of the weighted rule minus each count rule. Run: python -c ... or --ci."""
    rep = json.loads((ROOT / "outputs" / "verifier" / "weighted_report.json").read_text())
    w, b, t = np.array([rep["weights"][m] for m in MODELS]), rep["intercept"], rep["threshold"]
    ok = lambda v: float(np.dot(w, x_of(v)) + b) >= t  # noqa: E731
    test = walls("test")
    rules = {"PoC": (CURRENT, None), "chosen count": (load_rule(), None), "weighted": (CURRENT, ok)}
    rows = []  # (source wall, perturbed?, {rule: wrong?})
    for p, r, ex, _, pert in test:
        wrong = {}
        for name, (rule, f) in rules.items():
            v = redecide(p, r, ex, rule, own_ok=f, own_models=EXTRA)["verdict"]
            wrong[name] = (v == "pass") if pert else (v == "fail")
        rows.append((p["wall"] if pert else p["id"], pert, wrong))
    by_wall: dict[str, list] = {}
    for row in rows:
        by_wall.setdefault(row[0], []).append(row)
    ids = sorted(by_wall)
    rng = np.random.default_rng(seed)

    def total(sample, name):
        o = [x for x in sample if not x[1]]
        q = [x for x in sample if x[1]]
        return np.mean([x[2][name] for x in o]) + np.mean([x[2][name] for x in q])

    for other in ("PoC", "chosen count"):
        diffs = []
        for _ in range(n_boot):
            s = [x for i in rng.choice(ids, size=len(ids)) for x in by_wall[i]]
            diffs.append(total(s, "weighted") - total(s, other))
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        print(f"weighted - {other:13} (FR + missed): {total(rows, 'weighted') - total(rows, other):+.3f}  95% CI [{lo:+.3f} {hi:+.3f}]")


if __name__ == "__main__" and "--ci" in sys.argv:
    paired_ci()
