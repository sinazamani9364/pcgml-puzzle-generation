"""Difficulty control across the project's stages, on the same requests (the first 100 PoC requests).

    python scripts/final_comparison.py [--requests 100] [--boot 2000]

Each row is one way of producing ONE puzzle per request, graded by solver plays that did not choose it:
  base Qwen3-8B (PoC prompt)     poc_qwen8b, plays 0-2
  PoC fine-tuned generator       poc_gen, plays 0-2
  stage-2 generator, 1 sample    final_gen2 candidate 0, plays 0-2
  stage-3 generator, 1 sample    final3_gen3 candidate 0, plays 0-2   (hindsight labels + tier balancing)
  stage-2, select best of K      final_gen2_selected, EVALUATION plays 3-5 (plays 0-2 chose it)
  stage-2, composed groups       final_gen2_comp_selected, fresh plays 0-2 (never played before)
  stage-3, select / composed     the same for final3_gen3, once those runs exist
  "+ reassign": the selected boards with each group's requested tier reassigned from its selection
  plays (scripts/final_comparison.py reassign), graded on plays 3-5; separates that step from composition.
Validity: the chosen verifier rule (outputs/verifier/rule.json) re-decided from the stored votes; rows
whose candidates are not verified yet are reported on all parsed puzzles ("valid" = None).
Tiers: the chosen ladder (outputs/difficulty/ladder.json). Per row: valid per 100 requests, Spearman rho
(requested vs measured group tier), exact tier match, MAE, with 95% bootstrap CIs over puzzles; and
paired differences (same requests) against the stage-2 one-sample row.
Output: outputs/final/comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from conngen.difficulty.ladder import group_tiers, load_games, load_ladder  # noqa: E402
from conngen.sets import extra_votes, latest_results, read_jsonl  # noqa: E402
from conngen.stats import spearman  # noqa: E402
from conngen.verifier.redecide import load_rule, redecide  # noqa: E402

SEL, EVAL = {0, 1, 2}, {3, 4, 5}


def req_idx(p: dict) -> int:
    return p["request_idx"] if "request_idx" in p else int(p["id"].rsplit("-", 1)[1])


def gen_rows(name: str) -> list[dict]:
    return read_jsonl(ROOT / "outputs" / "generated" / f"{name}.jsonl")


def validity(name: str, base: str, rule) -> dict[str, bool] | None:
    """id -> passes the chosen rule; None if the set has no verifier run."""
    if base.startswith("poc_"):
        import verifier_rules  # PoC sets: rescue re-runs and their own extra-vote files

        d = verifier_rules.decide_set(base, rule)
        return {pid: x["verdict"] == "pass" for pid, x in d.items()}
    res = latest_results(base)
    if not res:
        return None
    ex = extra_votes(base)
    ps = {p["id"]: p for p in gen_rows(name)}
    return {pid: redecide(ps[pid], r, ex.get(pid, {}), rule)["verdict"] == "pass"
            for pid, r in res.items() if pid in ps and r.get("verdict") != "error"}


def measure(rows: list[dict], games: dict, ladder, plays: set[int]) -> list[tuple[list[int], list[int]]]:
    out = []
    for p in rows:
        ts = [t for t, _ in group_tiers(games.get(p["id"], []), ladder, plays)]
        if any(t is None for t in ts):
            continue
        out.append(([g["requested_tier"] for g in p["groups"]], ts))
    return out


def reassign(rows: list[dict], games: dict, ladder) -> list[dict]:
    """Give each group the requested tier its SELECTION plays (0-2) match best: the request is a multiset
    of tiers, so the easiest-measured group gets the lowest requested tier (ties keep generation order).
    Composed boards already do this (compose_candidates.py). Grade on plays 3-5 afterwards."""
    out = []
    for p in rows:
        ts = [t for t, _ in group_tiers(games.get(p["id"], []), ladder, SEL)]
        if any(t is None for t in ts):
            continue
        req = sorted(g["requested_tier"] for g in p["groups"])
        order = sorted(range(4), key=lambda j: (ts[j], j))
        new = [dict(g) for g in p["groups"]]
        for k, j in enumerate(order):
            new[j]["requested_tier"] = req[k]
        out.append({**p, "groups": new})
    return out


def stats(pz: list[tuple[list[int], list[int]]]) -> dict:
    if not pz:
        return {}
    r = np.array([x for a, _ in pz for x in a])
    m = np.array([x for _, b in pz for x in b])
    return {"rho": spearman(r, m), "exact": float(np.mean(r == m)), "mae": float(np.mean(np.abs(r - m))),
            "mean_measured_by_requested": {f"T{t}": float(m[r == t].mean()) for t in (1, 2, 3, 4) if (r == t).any()}}


def boot(pz, n: int, rng) -> dict:
    keys = ("rho", "exact", "mae")
    draws = {k: [] for k in keys}
    for _ in range(n):
        s = stats([pz[i] for i in rng.integers(0, len(pz), len(pz))])
        for k in keys:
            draws[k].append(s[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--novel", action="store_true",
                    help="drop boards with a group sharing >= 3 words with a fine-tuning source group (conngen.novelty)")
    ap.add_argument("--all-parsed", action="store_true", help="ignore validity everywhere (generator-only view)")
    args = ap.parse_args()
    ladder, rule = load_ladder(ROOT / "outputs/difficulty/ladder.json"), load_rule(ROOT / "outputs/verifier/rule.json")
    rng = np.random.default_rng(0)
    if args.novel:
        from conngen.novelty import board_has_copy

        novel = lambda p: not board_has_copy(p)  # noqa: E731

    # (label, generated file, verifier/solver run, plays that grade it, keep only candidate 0[, reassign tiers])
    spec = [
        ("base Qwen3-8B, 1 sample", "poc_qwen8b", "poc_qwen8b", SEL, False),
        ("PoC fine-tuned, 1 sample", "poc_gen", "poc_gen", SEL, False),
        ("stage 2, 1 sample", "final_gen2", "final_gen2", SEL, True),
        ("stage 3, 1 sample", "final3_gen3", "final3_gen3", SEL, True),
        ("stage 2, select best of K", "final_gen2_selected", "final_gen2", EVAL, False),
        ("stage 3, select best of K", "final3_gen3_selected", "final3_gen3", EVAL, False),
        ("stage 2, best of K + reassign", "final_gen2_selected", "final_gen2", EVAL, False, True),
        ("stage 3, best of K + reassign", "final3_gen3_selected", "final3_gen3", EVAL, False, True),
        ("stage 2, composed groups", "final_gen2_comp_selected", "final_gen2_comp", SEL, False),
        ("stage 3, composed groups", "final3_gen3_comp_selected", "final3_gen3_comp", SEL, False),
        ("stage 2, best of K, weighted verifier", "final_gen2_selected_w", "final_gen2", EVAL, False),
        ("stage 2, composed, weighted verifier", "final_gen2_comp_selected_w", "final_gen2_comp", SEL, False),
        ("stage 3, best of K, weighted verifier", "final3_gen3_selected_w", "final3_gen3", EVAL, False),
        ("stage 3, composed, weighted verifier", "final3_gen3_comp_selected_w", "final3_gen3_comp", SEL, False),
    ]
    table, per_req = [], {}
    for label, name, base, plays, first_only, *re in spec:
        rows = [p for p in gen_rows(name) if req_idx(p) < args.requests]
        if first_only:  # each request's first parsed candidate, as select_candidates.py's one-sample row
            first = {}
            for p in sorted(rows, key=lambda p: p["cand"]):
                first.setdefault(p["request_idx"], p)
            rows = list(first.values())
        if args.novel:
            rows = [p for p in rows if novel(p)]
        if not rows:
            continue
        val = None if args.all_parsed or "_selected" in name else validity(name, base, rule)
        if val is not None:
            rows = [p for p in rows if val.get(p["id"])]
        if re and re[0]:
            rows = reassign(rows, load_games(base), ladder)
        pz = measure(rows, load_games(base), ladder, plays)
        if not pz:
            print(f"{label:30} (not played yet)")
            continue
        n_valid = len(rows) if (val is not None or "_selected" in name) and not args.all_parsed else None
        row = {"label": label, "set": name, "plays": sorted(plays), "puzzles_measured": len(pz),
               "valid_per_100_requests": None if n_valid is None else 100 * n_valid / args.requests,
               **stats(pz), "ci95": boot(pz, args.boot, rng)}
        table.append(row)
        games = load_games(base)
        per_req[label] = {req_idx(p): m[0] for p in rows if (m := measure([p], games, ladder, plays))}
        v = "  -  " if row["valid_per_100_requests"] is None else f"{row['valid_per_100_requests']:5.1f}"
        ci = row["ci95"]
        print(f"{label:30} valid/100 {v}  n={len(pz):3}  rho {row['rho']:.3f} [{ci['rho'][0]:.2f},{ci['rho'][1]:.2f}]  "
              f"exact {row['exact']:.2f}  MAE {row['mae']:.2f} [{ci['mae'][0]:.2f},{ci['mae'][1]:.2f}]")

    paired = []
    ref = "stage 2, 1 sample"
    for row in table:
        a, b = per_req.get(ref), per_req.get(row["label"])
        if row["label"] == ref or not a or not b:
            continue
        common = sorted(set(a) & set(b))
        d = {"vs": ref, "label": row["label"], "common_requests": len(common)}
        diffs = {k: [] for k in ("rho", "exact", "mae")}
        for _ in range(args.boot):
            idx = [common[i] for i in rng.integers(0, len(common), len(common))]
            sa, sb = stats([a[i] for i in idx]), stats([b[i] for i in idx])
            for k in diffs:
                diffs[k].append(sb[k] - sa[k])
        sa, sb = stats([a[i] for i in common]), stats([b[i] for i in common])
        for k, v in diffs.items():
            d[k] = {"diff": sb[k] - sa[k], "ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]}
        paired.append(d)
        print(f"  paired vs {ref}: {row['label']:28} n={len(common):3}  "
              + "  ".join(f"d{k} {d[k]['diff']:+.3f} [{d[k]['ci95'][0]:+.2f},{d[k]['ci95'][1]:+.2f}]" for k in diffs))

    out = ROOT / "outputs" / "final"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / ("comparison" + ("_all_parsed" if args.all_parsed else "") + ("_novel" if args.novel else "") + ".json")
    dest.write_text(json.dumps({"ladder": ladder.label, "rule": rule.label, "requests": args.requests,
                                "all_parsed": args.all_parsed, "novel": args.novel, "rows": table, "paired": paired}, indent=2))
    print(f"-> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
