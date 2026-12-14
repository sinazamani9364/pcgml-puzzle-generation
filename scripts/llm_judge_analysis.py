"""Analyse the LLM-judge answers for the pack from scripts/make_llm_rater_pack.py.

    python scripts/llm_judge_analysis.py [--boot 2000]

Inputs (outputs/llm_judge/): key.json, solve.json, rate_a.json, rate_b.json, rate_c.json. The answer
files may be pasted as-is (a ```json fence around the array is stripped).
Reports, over the judged puzzles:
  fairness   share of groups fair / questionable / unfair, problem codes, boards with all four groups
             fair, boards with an equally defensible alternative solution, mean quality (1-5)
  difficulty Spearman rho of the judge's 1-4 difficulty and of its blind solve (found? at which
             submission rank; 5 = not found) against the requested tier and the ladder tier measured on
             fresh plays; mean judge difficulty per requested tier; 95% bootstrap CIs over puzzles
  herrings   judge's red-herring count per board (rating) and misleading words (blind solve) against
             the requested herring level and the verifier's red-herring count
Output: outputs/llm_judge/analysis.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.ladder import group_tiers, load_games, load_ladder  # noqa: E402
from conngen.puzzle import key as wkey  # noqa: E402
from conngen.sets import latest_results, read_jsonl  # noqa: E402
from conngen.stats import spearman  # noqa: E402

D = ROOT / "outputs" / "llm_judge"
LEVEL = {"none": 0, "low": 1, "high": 2}
RUN = {"final_gen2_comp_selected": ("final_gen2_comp", {0, 1, 2}), "final_gen2_comp_selected_w": ("final_gen2_comp", {0, 1, 2}),
       "final_gen2_selected": ("final_gen2", {3, 4, 5}), "final3_gen3_selected": ("final3_gen3", {3, 4, 5}),
       "final3_gen3_comp_selected": ("final3_gen3_comp", {0, 1, 2})}


def load_answer(path: Path) -> list[dict]:
    text = path.read_text()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return json.loads(m.group(1) if m else text)


def boot_rho(pz: list, xi: int, yi: int, n: int, rng) -> list[float]:
    """pz: per puzzle a list of per-group tuples; rho between tuple fields xi and yi, puzzles resampled."""
    def rho(ps):
        a = [g[xi] for p in ps for g in p]
        b = [g[yi] for p in ps for g in p]
        return spearman(np.array(a, float), np.array(b, float))
    draws = [rho([pz[i] for i in rng.integers(0, len(pz), len(pz))]) for _ in range(n)]
    return [rho(pz), float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    key = json.loads((D / "key.json").read_text())
    set_name = key["set"]
    run, plays = RUN[set_name]
    puzzles = {p["id"]: p for p in read_jsonl(ROOT / "outputs" / "generated" / f"{set_name}.jsonl")}
    games, res = load_games(run), latest_results(run)
    ladder = load_ladder(ROOT / "outputs" / "difficulty" / "ladder.json")

    solve = {e["puzzle"]: e for e in load_answer(D / "solve.json")} if (D / "solve.json").exists() else {}
    rate = {}
    for part in "abc":
        f = D / f"rate_{part}.json"
        if f.exists():
            rate.update({e["puzzle"]: e for e in load_answer(f)})
    print(f"answers: solve {len(solve)} puzzles, rate {len(rate)} puzzles (of {len(key['puzzles'])})")

    groups_rows, per_puzzle, board_rows, problems = [], [], [], Counter()
    solve_issues = 0
    for pid, k in key["puzzles"].items():
        p = puzzles[k["id"]]
        ladder_t = [t for t, _ in group_tiers(games.get(p["id"], []), ladder, plays)]
        gkeys = [frozenset(wkey(w) for w in g["words"]) for g in p["groups"]]
        # blind solve: submission rank at which each intended group was found (5 = not found)
        rank = [5] * 4
        if pid in solve:
            board = {wkey(w) for w in p["board"]}
            used = [wkey(w) for g in solve[pid]["groups"] for w in g["words"]]
            solve_issues += len(used) != 16 or set(used) != board
            for r, g in enumerate(solve[pid]["groups"], 1):
                s = frozenset(wkey(w) for w in g["words"])
                if s in gkeys and rank[gkeys.index(s)] == 5:
                    rank[gkeys.index(s)] = r
        if pid not in rate:
            continue
        rt = rate[pid]
        rows = []
        for letter, gi in k["letters"].items():
            gr = rt["groups"][letter]
            problems.update(gr.get("problems", []))
            row = {"puzzle": pid, "group": gi, "requested": p["groups"][gi]["requested_tier"], "ladder": ladder_t[gi],
                   "judge_difficulty": gr["difficulty"], "fairness": gr["fairness"], "solve_rank": rank[gi],
                   "found": rank[gi] < 5, "red_herrings": len(gr.get("red_herrings", []))}
            groups_rows.append(row)
            rows.append(row)
        per_puzzle.append([(r["requested"], r["ladder"] or np.nan, r["judge_difficulty"], r["solve_rank"]) for r in rows])
        herr = {wkey(w) for g in rt["groups"].values() for w in g.get("red_herrings", [])}
        board_rows.append({"puzzle": pid, "id": p["id"], "requested_herrings": LEVEL[p["request"]["herrings"]],
                           "verifier_herrings": len(res.get(p["id"], {}).get("red_herrings", [])),
                           "judge_herrings": len(herr), "misleading_words": len(solve.get(pid, {}).get("misleading_words", [])),
                           "all_fair": all(r["fairness"] == "fair" for r in rows),
                           "alternative": bool(rt.get("alternative_solution")), "quality": rt.get("quality"),
                           "solved_all": all(r["found"] for r in rows), "note": rt.get("note", "")})

    if not groups_rows:
        print("no rated puzzles yet")
        return
    n_g, n_b = len(groups_rows), len(board_rows)
    fair = Counter(r["fairness"] for r in groups_rows)
    rep = {
        "set": set_name, "puzzles_rated": n_b, "groups_rated": n_g, "solve_format_issues": solve_issues,
        "fairness": {
            "group_share": {k: v / n_g for k, v in fair.items()},
            "problem_counts": dict(problems),
            "boards_all_groups_fair": sum(b["all_fair"] for b in board_rows) / n_b,
            "boards_with_alternative_solution": sum(b["alternative"] for b in board_rows) / n_b,
            "mean_quality": float(np.mean([b["quality"] for b in board_rows if b["quality"] is not None])),
            "quality_counts": dict(Counter(b["quality"] for b in board_rows)),
        },
        "difficulty": {
            "rho_requested_vs_judge": boot_rho(per_puzzle, 0, 2, args.boot, rng),
            "rho_ladder_vs_judge": boot_rho(per_puzzle, 1, 2, args.boot, rng),
            "rho_requested_vs_solve_rank": boot_rho(per_puzzle, 0, 3, args.boot, rng),
            "rho_ladder_vs_solve_rank": boot_rho(per_puzzle, 1, 3, args.boot, rng),
            "judge_difficulty_by_requested": {f"T{t}": float(np.mean([r["judge_difficulty"] for r in groups_rows if r["requested"] == t]))
                                              for t in (1, 2, 3, 4) if any(r["requested"] == t for r in groups_rows)},
            "found_rate_by_requested": {f"T{t}": float(np.mean([r["found"] for r in groups_rows if r["requested"] == t]))
                                        for t in (1, 2, 3, 4) if any(r["requested"] == t for r in groups_rows)},
            "boards_fully_solved_blind": sum(b["solved_all"] for b in board_rows) / n_b if solve else None,
        },
        "herrings": {
            "rho_requested_vs_judge_count": spearman(np.array([b["requested_herrings"] for b in board_rows], float), np.array([b["judge_herrings"] for b in board_rows], float)),
            "rho_requested_vs_misleading_in_solve": spearman(np.array([b["requested_herrings"] for b in board_rows], float), np.array([b["misleading_words"] for b in board_rows], float)) if solve else None,
            "rho_verifier_vs_judge_count": spearman(np.array([b["verifier_herrings"] for b in board_rows], float), np.array([b["judge_herrings"] for b in board_rows], float)),
            "mean_judge_count_by_requested": {lv: float(np.mean([b["judge_herrings"] for b in board_rows if b["requested_herrings"] == i]))
                                              for lv, i in LEVEL.items() if any(b["requested_herrings"] == i for b in board_rows)},
        },
        "boards": board_rows,
        "groups": groups_rows,
    }
    (D / "analysis.json").write_text(json.dumps(rep, indent=2, default=lambda x: None if x != x else x))
    f, d, h = rep["fairness"], rep["difficulty"], rep["herrings"]
    ci = lambda v: f"{v[0]:.3f} [{v[1]:.2f}, {v[2]:.2f}]"  # noqa: E731
    print(f"FAIRNESS ({n_g} groups, {n_b} boards): groups " + ", ".join(f"{k} {v:.0%}" for k, v in f["group_share"].items())
          + f"; boards all-fair {f['boards_all_groups_fair']:.0%}; alternative solution {f['boards_with_alternative_solution']:.0%}; quality {f['mean_quality']:.2f}/5")
    print(f"  problems: {f['problem_counts']}")
    print(f"DIFFICULTY  requested~judge {ci(d['rho_requested_vs_judge'])}   ladder~judge {ci(d['rho_ladder_vs_judge'])}")
    print(f"            requested~solve rank {ci(d['rho_requested_vs_solve_rank'])}   ladder~solve rank {ci(d['rho_ladder_vs_solve_rank'])}")
    print(f"            judge difficulty by requested tier {d['judge_difficulty_by_requested']}; found blind {d['found_rate_by_requested']}")
    print(f"HERRINGS    requested~judge count {h['rho_requested_vs_judge_count']:.3f}  verifier~judge {h['rho_verifier_vs_judge_count']:.3f}  by level {h['mean_judge_count_by_requested']}")
    if solve_issues:
        print(f"note: {solve_issues} blind-solve answers did not use the 16 board words exactly once")
    print(f"-> {(D / 'analysis.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
