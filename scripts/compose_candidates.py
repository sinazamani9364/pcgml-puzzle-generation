"""Group-level selection: assemble new boards from the best-matching GROUPS of a request's candidates.

    python scripts/compose_candidates.py --name final_gen2 [--r 3] [--out final_gen2_comp]

Whole-puzzle selection (scripts/select_candidates.py) can only pick one of K boards, so a request for
[T1, T3, T4, T4] is stuck with whatever mix each board happens to have. Here every request's K
candidates contribute their 4K groups, each with the tier it measured on the SELECTION plays (ids 0-2)
under the chosen ladder, and a new board is built from the 4 groups whose measured tiers best match
the requested tiers (sum of |requested - measured| after sorting both).

Composed boards are new puzzles: they are verified from scratch and get FRESH solver plays, so a
group's difficulty is measured again in its new context (red herrings change with the board).

Constraints on a composition: 16 distinct words, 4 distinct connections, the cheap checks of
generate_lora (structural_issues), no word with a quote or backslash, and no group that shares >= 3 of
its 4 words with a group of the fine-tuning sources (OCW, seed1, the PoC generated sets): generate_lora
only rejects near-copies of OCW, and the stage-3 generator reproduces many of its PoC training groups. Pool: groups whose own words
Llama-70B accepted (its member votes are stored for every candidate); the full pool only if that
leaves no composition. Ties: more Llama-accepted groups, then fewer source boards (more coherent),
then candidate order. Up to --r compositions per request (distinct group sets), best first: the
verifier checks them lazily in that order (select_candidates.py --rank-by cand).
Output: outputs/generated/<out>.jsonl (request_idx, cand = composition rank, sources) + <out>_stats.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.ladder import LADDER_PATH, group_tiers, load_games, load_ladder  # noqa: E402
from conngen.generate.teacher import structural_issues  # noqa: E402
from conngen.novelty import near_copy, source_index  # noqa: E402
from conngen.puzzle import key, make_board  # noqa: E402

SEL = {0, 1, 2}
def dist(req: list[int], meas: list[int]) -> int:
    return sum(abs(a - b) for a, b in zip(sorted(req), sorted(meas)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="candidate set, e.g. final_gen2")
    ap.add_argument("--out", default=None, help="default <name>_comp")
    ap.add_argument("--r", type=int, default=3, help="compositions per request")
    ap.add_argument("--ladder", type=Path, default=LADDER_PATH)
    ap.add_argument("--limit", type=int, default=0, help="first N requests only (smoke tests)")
    ap.add_argument("--allow-copies", action="store_true", help="skip the near-copy check against the training sets")
    args = ap.parse_args()
    out_name = args.out or f"{args.name}_comp"

    ladder = load_ladder(args.ladder)
    train_idx = {} if args.allow_copies else source_index()
    games = load_games(args.name)
    l70: dict[str, list] = {}
    vp = ROOT / "outputs" / "verifier" / args.name / "extra_votes.jsonl"
    for l in (vp.read_text().splitlines() if vp.exists() else []):
        r = json.loads(l)
        if r.get("model") == "llama70" and "member" in r and "error" not in r:
            l70[r["id"]] = r["member"]

    by_req: dict[int, list[dict]] = defaultdict(list)
    for l in (ROOT / "outputs" / "generated" / f"{args.name}.jsonl").read_text().splitlines():
        c = json.loads(l)
        by_req[c["request_idx"]].append(c)
    reqs = sorted(by_req)[: args.limit or None]

    out, stats = [], {"requests": len(reqs), "composed": 0, "fallback_full_pool": 0, "none": 0,
                      "best_distance": [], "whole_best_distance": [], "sources": [],
                      "groups_dropped_near_copy": 0}
    for i in reqs:
        cs = sorted(by_req[i], key=lambda c: c["cand"])
        req = cs[0]["request"]["tiers"]
        pool, whole = [], []
        for c in cs:
            ts = [t for t, _ in group_tiers(games.get(c["id"], []), ladder, SEL)]
            if any(t is None for t in ts):
                continue
            whole.append(dist(req, ts))
            mem = l70.get(c["id"])
            for gi, (g, t) in enumerate(zip(c["groups"], ts)):
                if any(ch in w for w in g["words"] for ch in '"\\'):
                    continue
                ks = frozenset(key(w) for w in g["words"])
                if train_idx and near_copy(ks, train_idx):
                    stats["groups_dropped_near_copy"] += 1
                    continue
                pool.append({"g": g, "t": t, "keys": ks, "holds": mem is not None and ks <= set(mem[gi]), "src": c["id"], "cand": c["cand"]})
        best_whole = min(whole) if whole else None

        def compositions(p: list[dict]) -> list[tuple]:
            found = []
            for combo in itertools.combinations(range(len(p)), 4):
                gs = [p[j] for j in combo]
                if len(frozenset().union(*[g["keys"] for g in gs])) != 16:
                    continue
                if structural_issues([g["g"] for g in gs]):
                    continue
                d = dist(req, [g["t"] for g in gs])
                score = (d, -sum(g["holds"] for g in gs), len({g["src"] for g in gs}), sorted(g["cand"] for g in gs))
                found.append((score, gs))
            return sorted(found, key=lambda x: x[0])

        found = compositions([g for g in pool if g["holds"]])
        if not found:
            found = compositions(pool)
            stats["fallback_full_pool"] += bool(found)
        if not found:
            stats["none"] += 1
            continue
        stats["composed"] += 1
        stats["best_distance"].append(found[0][0][0])
        stats["whole_best_distance"].append(best_whole)
        for r, (score, gs) in enumerate(found[: args.r]):
            pid = f"{out_name.replace('_', '-')}-{i:04d}-r{r}"
            ordered = sorted(gs, key=lambda g: g["t"])  # easiest measured group gets the easiest requested tier
            groups = [
                {**{k: v for k, v in g["g"].items() if k != "requested_tier"}, "id": f"{pid}_{j}", "requested_tier": t,
                 "source_group": g["g"]["id"], "sel_tier": g["t"]}
                for j, (g, t) in enumerate(zip(ordered, sorted(req)))
            ]
            out.append({"id": pid, "request_idx": i, "cand": r, "source": "composed", "split": "generated",
                        "request": cs[0]["request"], "groups": groups, "board": make_board(groups, seed=pid),
                        "issues": [], "sources": sorted({g["src"] for g in gs}), "sel_distance": score[0]})
            if r == 0:
                stats["sources"].append(len({g["src"] for g in gs}))

    dest = ROOT / "outputs" / "generated" / f"{out_name}.jsonl"
    with open(dest, "w", encoding="utf-8") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    bd, wd = np.array(stats.pop("best_distance")), np.array([x for x in stats.pop("whole_best_distance") if x is not None])
    src = stats.pop("sources")
    stats.update({
        "boards": len(out),
        "sel_distance_composed_mean": float(bd.mean()) if len(bd) else None,
        "sel_distance_composed_exact": float(np.mean(bd == 0)) if len(bd) else None,
        "sel_distance_best_whole_mean": float(wd.mean()) if len(wd) else None,
        "sel_distance_best_whole_exact": float(np.mean(wd == 0)) if len(wd) else None,
        "source_boards_per_composition": {n: src.count(n) for n in sorted(set(src))},
    })
    (ROOT / "outputs" / "generated" / f"{out_name}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"-> {dest.relative_to(ROOT)}  (selection-play distances are optimistic: fresh plays decide)")


if __name__ == "__main__":
    main()
