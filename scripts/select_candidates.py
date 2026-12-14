"""Generate-and-select: rank each request's candidates, verify in rank order, keep the best valid one.

    python scripts/select_candidates.py rank   --name final_gen2
    python scripts/select_candidates.py next   --name final_gen2 --round 1   # ids to verify this round
    python scripts/select_candidates.py final  --name final_gen2
    python scripts/select_candidates.py report --name final_gen2

Candidates: outputs/generated/<name>.jsonl (scripts/generate_lora.py --k K; request_idx, cand).
Ranking: distance between requested and measured tiers, sum over the four groups, with measured
tiers from the SELECTION plays (play ids 0-2) under the chosen ladder (outputs/difficulty/ladder.json).
Verification is lazy: round r verifies the rank-r candidate of every request that has no valid
candidate yet (round 1 also verifies candidate 0, for the one-sample comparison). Validity is the
chosen rule (outputs/verifier/rule.json) re-decided from the stored votes (conngen.verifier.redecide).
final: per request, the best-ranked valid candidate -> outputs/generated/<name>_selected.jsonl.
report: requested vs measured on the EVALUATION plays (ids 3-5: run_solver --plays 6 --resume on the
selected puzzles), so no puzzle is graded by the plays that chose it; the same numbers on the
selection plays are reported too, to show how much selecting on them would flatter the result.
Outputs under outputs/select/<name>/.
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

from conngen.difficulty.ladder import LADDER_PATH, group_tiers, load_games, load_ladder  # noqa: E402
from conngen.sets import extra_votes, latest_results  # noqa: E402
from conngen.stats import spearman  # noqa: E402
from conngen.verifier.redecide import CURRENT, RULE_PATH, load_rule, load_weighted, redecide  # noqa: E402

SEL, EVAL = {0, 1, 2}, {3, 4, 5}


def load_candidates(name: str) -> dict[int, list[dict]]:
    by_req: dict[int, list[dict]] = {}
    for l in (ROOT / "outputs" / "generated" / f"{name}.jsonl").read_text().splitlines():
        c = json.loads(l)
        by_req.setdefault(c["request_idx"], []).append(c)
    return {i: sorted(cs, key=lambda c: c["cand"]) for i, cs in sorted(by_req.items())}


def tiers(c: dict, games: dict, ladder, plays: set[int]) -> list[int] | None:
    ts = [t for t, _ in group_tiers(games.get(c["id"], []), ladder, plays)]
    return None if any(t is None for t in ts) else ts


def distance(c: dict, games: dict, ladder) -> float:
    ts = tiers(c, games, ladder, SEL)
    if ts is None:
        return float("inf")  # not played by every rung: ranked last
    return float(sum(abs(t - g["requested_tier"]) for t, g in zip(ts, c["groups"])))


def valid(name: str, rule, suffix: str, weighted=None) -> dict[str, dict]:
    """id -> redecide() result, for every verified candidate. A verification that ended in an error
    counts as not verified, so `next` lists it again (job 333070: all judges down -> all errors).
    weighted: load_weighted() output; replaces the count rule for own-group cells."""
    res, ex = latest_results(name), extra_votes(name, suffix)
    cands = {c["id"]: c for cs in load_candidates(name).values() for c in cs}
    kw = {} if weighted is None else {"own_ok": weighted[0], "own_models": weighted[1]}
    r_ = rule if weighted is None else CURRENT
    return {pid: redecide(cands[pid], r, ex.get(pid, {}), r_, **kw) for pid, r in res.items()
            if pid in cands and r.get("verdict") != "error"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["rank", "next", "final", "report"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--ladder", type=Path, default=LADDER_PATH)
    ap.add_argument("--rule", type=Path, default=RULE_PATH)
    ap.add_argument("--votes-suffix", default="", help="extra_votes<suffix>.jsonl (smoke tests)")
    ap.add_argument("--requests", type=int, default=None, help="requests asked for (default: from the summary)")
    ap.add_argument("--rank-by", choices=["plays", "cand"], default="plays",
                    help="cand: keep the order the candidates come in (composed boards: scripts/compose_candidates.py)")
    ap.add_argument("--weighted", action="store_true",
                    help="validity by the reliability-weighted judge rule (outputs/verifier/weighted_report.json)")
    ap.add_argument("--tag", default="", help="suffix for <name>_selected<tag>/_first<tag>.jsonl and report<tag>.json")
    ap.add_argument("--eval-plays", default="3,4,5",
                    help="play ids that grade the selected puzzles; composed boards were never played, so 0,1,2 are fresh")
    args = ap.parse_args()

    out = ROOT / "outputs" / "select" / args.name
    out.mkdir(parents=True, exist_ok=True)
    ladder, rule = load_ladder(args.ladder), load_rule(args.rule)
    weighted = load_weighted() if args.weighted else None
    rule_label = weighted[2] if weighted else rule.label
    eval_plays = {int(x) for x in args.eval_plays.split(",")}
    cands = load_candidates(args.name)
    games = load_games(args.name)

    if args.step == "rank":
        ranks = {}
        for i, cs in cands.items():
            if args.rank_by == "cand":
                ranks[i] = [c["id"] for c in cs]
                continue
            d = {c["id"]: distance(c, games, ladder) for c in cs}
            ranks[i] = sorted(d, key=lambda pid: (d[pid], pid))
        (out / "ranks.json").write_text(json.dumps({"ladder": ladder.label, "ranks": ranks}, indent=2))
        unplayed = 0 if args.rank_by == "cand" else sum(1 for cs in cands.values() for c in cs if distance(c, games, ladder) == float("inf"))
        print(f"ranked {sum(len(v) for v in cands.values())} candidates of {len(cands)} requests ({unplayed} not fully played)")
        return

    ranks = {int(i): v for i, v in json.loads((out / "ranks.json").read_text())["ranks"].items()}
    dec = valid(args.name, rule, args.votes_suffix, weighted)
    ok = {pid for pid, d in dec.items() if d["verdict"] == "pass"}

    if args.step == "next":
        todo = []
        for i, order in ranks.items():
            if args.round == 1:
                todo.append(cands[i][0]["id"])  # candidate 0: the one-sample comparison
            if any(pid in ok for pid in order[: args.round - 1]):
                continue
            if args.round <= len(order):
                todo.append(order[args.round - 1])
        todo = [pid for pid in dict.fromkeys(todo) if pid not in dec]
        (out / f"verify_round{args.round}{args.tag}.txt").write_text("".join(pid + "\n" for pid in todo))
        print(f"round {args.round}: {len(todo)} candidates to verify ({len(ok)} valid so far, rule: {rule_label})")
        return

    if args.step == "final":
        sel, first = [], []
        for i, order in ranks.items():
            pick = next((pid for pid in order if pid in ok), None)
            by_id = {c["id"]: c for c in cands[i]}
            if pick:
                sel.append({**by_id[pick], "rank": order.index(pick) + 1})
            if cands[i][0]["id"] in ok:
                first.append(cands[i][0])
        for suffix, rows in (("selected", sel), ("first", first)):
            with open(ROOT / "outputs" / "generated" / f"{args.name}_{suffix}{args.tag}.jsonl", "w", encoding="utf-8") as f:
                for c in rows:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"{len(sel)} of {len(ranks)} requests have a valid candidate (rank used: {dict(Counter(c['rank'] for c in sel))}); "
              f"candidate 0 valid for {len(first)}")
        return

    # report
    n_req = args.requests or json.loads((ROOT / "outputs" / "generated" / f"{args.name.rsplit('_', 1)[0]}_summary.json").read_text())["requests"]

    def block(rows: list[dict], plays: set[int]) -> dict:
        req, meas, unplayed = [], [], 0
        for c in rows:
            ts = tiers(c, games, ladder, plays)
            if ts is None:
                unplayed += 1
                continue
            req += [g["requested_tier"] for g in c["groups"]]
            meas += ts
        req, meas = np.array(req), np.array(meas)
        if not len(req):
            return {"puzzles": len(rows), "unplayed": unplayed}
        return {
            "puzzles": len(rows),
            "unplayed": unplayed,
            "spearman_requested_vs_measured": spearman(req, meas),
            "exact_tier_match": float(np.mean(req == meas)),
            "mean_abs_tier_error": float(np.mean(np.abs(req - meas))),
            "measured_tier_share": {f"T{t}": float(np.mean(meas == t)) for t in (1, 2, 3, 4)},
            "mean_measured_by_requested": {f"T{t}": float(meas[req == t].mean()) for t in (1, 2, 3, 4) if (req == t).any()},
        }

    def rows(suffix: str) -> list[dict]:
        p = ROOT / "outputs" / "generated" / f"{args.name}_{suffix}{args.tag}.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    sel, first = rows("selected"), rows("first")
    report = {
        "ladder": ladder.label,
        "rule": rule_label,
        "requests": n_req,
        "candidates": sum(len(v) for v in cands.values()),
        "verified": len(dec),
        "eval_plays": sorted(eval_plays),
        "first_candidate": {"valid_per_100_requests": 100 * len(first) / n_req, **block(first, SEL if args.rank_by == "plays" else eval_plays)},
        "selected": {"valid_per_100_requests": 100 * len(sel) / n_req, "eval_plays": block(sel, eval_plays),
                     **({"selection_plays": block(sel, SEL)} if eval_plays != SEL else {})},
    }
    (out / f"report{args.tag}.json").write_text(json.dumps(report, indent=2))
    f, s = report["first_candidate"], report["selected"]
    fmt = lambda b: (f"rho {b['spearman_requested_vs_measured']:.3f}  exact {b['exact_tier_match']:.2f}  MAE {b['mean_abs_tier_error']:.2f}"  # noqa: E731
                     if "exact_tier_match" in b else f"(no measured groups; {b.get('unplayed', 0)} unplayed)")
    print(f"{report['candidates']} candidates, {report['verified']} verified; ladder {ladder.label}; rule {rule_label}")
    print(f"  one sample (candidate 0)     valid/100 {f['valid_per_100_requests']:5.1f}  {fmt(f)}")
    print(f"  selected, evaluation plays   valid/100 {s['valid_per_100_requests']:5.1f}  {fmt(s['eval_plays'])}")
    if "selection_plays" in s:
        print(f"  selected, selection plays    (optimistic)     {fmt(s['selection_plays'])}")


if __name__ == "__main__":
    main()
