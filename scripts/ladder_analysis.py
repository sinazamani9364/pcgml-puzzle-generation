"""Choose the solver ladder on OCW human play; re-measure the generated sets with it.

    python scripts/ladder_analysis.py

Candidate ladders (conngen.difficulty.ladder.Ladder): the PoC rungs, and rungs with Llama-3.1-70B
on top (four tiers in every case, so the generator's T1-T4 interface is unchanged), each with
"found in any play" or "found in most plays". Chosen on OCW validation by Spearman rho between
tier and the human solve order (level 1 = found first ... 4 = not found), among ladders that put
at least 5% of groups in every tier; reported on test with
95% CIs (resampling walls). A ladder whose models lack plays is skipped.

Generated sets: requested vs measured tier and validity, for
  poc       PoC verifier  + PoC ladder (the Nov 17 numbers)
  verifier  new verifier  + PoC ladder (outputs/verifier/<set>_v2, scripts/verifier_rules.py)
  now       new verifier  + chosen ladder
Outputs: outputs/difficulty/ladder.json (chosen), outputs/difficulty/ladder_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.features import solver_features  # noqa: E402
from conngen.difficulty.ladder import POC, Ladder, load_games  # noqa: E402
from conngen.difficulty.ladder import ladder_tier as tier_of  # noqa: E402
from conngen.sets import latest_results  # noqa: E402
from conngen.stats import auc, spearman  # noqa: E402

OUT = ROOT / "outputs" / "difficulty"
ALL_MODELS = ["qwen3b", "llama8b", "qwen32", "llama70"]
MIN_TIER_SHARE = 0.05  # of OCW validation groups, per tier
SUFFIX = ""  # --suffix: also read smoke-test solver runs (outputs/solver/<name><suffix>)
MIN_COVERAGE = 0.9  # a ladder needs plays for this share of groups
CANDIDATES = [
    Ladder(rungs=r, min_share=s)
    for r in (
        (("qwen3b",), ("llama8b",), ("qwen32",)),
        (("qwen3b", "llama8b"), ("qwen32",), ("llama70",)),
        (("llama8b",), ("qwen32",), ("llama70",)),
        (("qwen3b",), ("llama8b", "qwen32"), ("llama70",)),
        (("qwen3b",), ("llama8b",), ("qwen32", "llama70")),
    )
    for s in (1e-9, 0.5)
]


def games_by_puzzle(name: str) -> dict[str, list[dict]]:
    return load_games(name, SUFFIX)


def available(ladder: Ladder, feats: list[dict]) -> bool:
    return sum(tier_of(f, ladder) is not None for f in feats) >= MIN_COVERAGE * len(feats)




def wall_boot(rows: list[dict], stat, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    by_wall: dict[str, list[dict]] = {}
    for r in rows:
        by_wall.setdefault(r["wall"], []).append(r)
    walls = sorted(by_wall)
    vals = []
    for _ in range(n):
        sample = [r for w in rng.choice(walls, size=len(walls)) for r in by_wall[w]]
        try:
            vals.append(stat(sample))
        except ValueError:
            pass
    return [float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))]


def ocw_rows() -> list[dict]:
    """One row per OCW group with a human label: wall, split, found, level, solver features."""
    games = games_by_puzzle("ocw")
    feats = {wid: solver_features(gs, 4, ALL_MODELS) for wid, gs in games.items()}
    rows = []
    for l in (OUT / "groups.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["found"] is None or r["wall"] not in feats or r["group"] >= len(feats[r["wall"]]):
            continue
        rows.append({"wall": r["wall"], "split": r["split"], "found": r["found"], "level": r["level"], **feats[r["wall"]][r["group"]]})
    return rows


def evaluate(ladder: Ladder, rows: list[dict]) -> dict:
    rs = [{**r, "tier": tier_of(r, ladder)} for r in rows]
    rs = [r for r in rs if r["tier"] is not None]
    lv = [r for r in rs if r["level"] is not None]
    t = np.array([r["tier"] for r in rs])
    return {
        "groups": len(rs),
        "rho_level": spearman([r["tier"] for r in lv], [r["level"] for r in lv]),
        "auc_found": auc([r["found"] for r in rs], [-r["tier"] for r in rs]),
        "tier_share": {f"T{k}": float(np.mean(t == k)) for k in (1, 2, 3, 4)},
        "human_found_rate": {f"T{k}": (float(np.mean([r["found"] for r in rs if r["tier"] == k])) if (t == k).any() else None) for k in (1, 2, 3, 4)},
        "_rows": rs,
    }


def generated(name: str, verifier: str, ladder: Ladder, n_req: int | None) -> dict:
    ps = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "outputs" / "generated" / f"{name}.jsonl").read_text().splitlines()}
    res = latest_results(verifier)
    games = games_by_puzzle(name)
    passed = [pid for pid, r in res.items() if r.get("verdict") == "pass" and pid in ps]
    req, meas, unplayed = [], [], 0
    herr = []
    for pid in passed:
        fs = solver_features(games.get(pid, []), 4, ALL_MODELS)
        herr.append((ps[pid]["request"]["herrings"], len(res[pid].get("red_herrings", []))))
        for g, f in zip(ps[pid]["groups"], fs):
            t = tier_of(f, ladder)
            if t is None:
                unplayed += 1
                continue
            req.append(g["requested_tier"])
            meas.append(t)
    req, meas = np.array(req), np.array(meas)
    mis = lambda n: "none" if n == 0 else "low" if n <= 2 else "high"  # noqa: E731
    out = {
        "passed": len(passed),
        "groups_measured": int(len(req)),
        "groups_unplayed": unplayed,
        "spearman_requested_vs_measured": spearman(req, meas) if len(req) > 2 else None,
        "exact_tier_match": float(np.mean(req == meas)) if len(req) else None,
        "mean_abs_tier_error": float(np.mean(np.abs(req - meas))) if len(req) else None,
        "measured_tier_share": {f"T{k}": float(np.mean(meas == k)) for k in (1, 2, 3, 4)} if len(req) else None,
        "mean_measured_by_requested": {f"T{k}": float(meas[req == k].mean()) for k in (1, 2, 3, 4) if (req == k).any()},
        "misdirection_exact_match": float(np.mean([a == mis(b) for a, b in herr])) if herr else None,
    }
    if n_req:
        out["valid_per_100_requests"] = 100 * len(passed) / n_req
    return out


def main() -> None:
    import argparse

    global SUFFIX, MIN_COVERAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="smoke test: read <name><suffix> runs, write ladder<suffix>.json")
    ap.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    args = ap.parse_args()
    SUFFIX, MIN_COVERAGE = args.suffix, args.min_coverage
    rows = ocw_rows()
    val = [r for r in rows if r["split"] == "validation"]
    test = [r for r in rows if r["split"] == "test"]

    table = []
    for lad in CANDIDATES:
        if not available(lad, val):
            print(f"skip (no plays yet): {lad.label}")
            continue
        table.append((lad, evaluate(lad, val)))
    # Every tier must be usable: a ladder that puts (almost) nothing in some tier cannot serve as
    # the generator's T1-T4 target, however well it ranks.
    usable = [t for t in table if min(t[1]["tier_share"].values()) >= MIN_TIER_SHARE]
    if usable:
        best, _ = max(usable, key=lambda t: t[1]["rho_level"])
    else:  # none qualifies: the most balanced one
        best, _ = max(table, key=lambda t: min(t[1]["tier_share"].values()))
        print(f"no ladder puts >= {MIN_TIER_SHARE:.0%} in every tier; taking the most balanced")

    print(f"\nOCW validation ({len(val)} groups)\n{'ladder':70} {'rho':>6} {'AUC':>6}  tier share")
    for lad, v in table:
        share = " ".join(f"{v['tier_share'][k]:.0%}" for k in ("T1", "T2", "T3", "T4"))
        print(f"{lad.label:70} {v['rho_level']:6.3f} {v['auc_found']:6.3f}  {share}" + ("   <- chosen" if lad == best else ""))

    report: dict = {"chosen": best.label, "validation": [{"ladder": l.label, **{k: v for k, v in e.items() if k != "_rows"}} for l, e in table], "test": {}}
    print(f"\nOCW test ({len(test)} groups)")
    for key_, lad in (("poc", POC), ("chosen", best)):
        e = evaluate(lad, test)
        rs = e.pop("_rows")
        lv = [r for r in rs if r["level"] is not None]
        e["rho_level_ci95"] = wall_boot(lv, lambda s: spearman([r["tier"] for r in s], [r["level"] for r in s]))
        e["auc_found_ci95"] = wall_boot(rs, lambda s: auc([r["found"] for r in s], [-r["tier"] for r in s]))
        report["test"][key_] = {"ladder": lad.label, **e}
        hf = " ".join(f"{k} {v:.2f}" if v is not None else f"{k} -" for k, v in e["human_found_rate"].items())
        print(f"  {key_:7} rho {e['rho_level']:.3f} {np.round(e['rho_level_ci95'], 3)}  AUC {e['auc_found']:.3f} {np.round(e['auc_found_ci95'], 3)}")
        print(f"          human found rate per tier: {hf}")
    best.save(OUT / f"ladder{SUFFIX}.json")

    n_req = json.loads((ROOT / "outputs" / "generated" / "poc_summary.json").read_text())["requests"]
    report["generated"] = {}
    for name in ("poc_gen", "poc_qwen8b"):
        v2 = f"{name}_v2{SUFFIX}" if (ROOT / "outputs" / "verifier" / f"{name}_v2{SUFFIX}").exists() else name
        rows_ = {
            "poc": generated(name, name, POC, n_req),
            "verifier": generated(name, v2, POC, n_req),
            "now": generated(name, v2, best, n_req),
        }
        report["generated"][name] = rows_
        print(f"\n{name}" + ("" if v2 != name else "   (no new verifier results yet: 'verifier'/'now' use the PoC verifier)"))
        for k, g in rows_.items():
            share = " ".join(f"{g['measured_tier_share'][t]:.0%}" for t in ("T1", "T2", "T3", "T4")) if g["measured_tier_share"] else "-"
            rho = "-" if g["spearman_requested_vs_measured"] is None else f"{g['spearman_requested_vs_measured']:.3f}"
            exact = "-" if g["exact_tier_match"] is None else f"{g['exact_tier_match']:.2f}"
            print(f"  {k:9} valid/100 {g['valid_per_100_requests']:5.1f}  rho {rho}  exact {exact}  "
                  f"shares {share}  (unplayed groups {g['groups_unplayed']})")

    (OUT / f"ladder_report{SUFFIX}.json").write_text(json.dumps(report, indent=2))
    print(f"\nchosen ladder -> {OUT / f'ladder{SUFFIX}.json'}; report -> {OUT / f'ladder_report{SUFFIX}.json'}")


if __name__ == "__main__":
    main()
