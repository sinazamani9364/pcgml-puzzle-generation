"""Export the final generated puzzle sets to the Wall Explorer (scripts/serve_viewer.sh), with tiers.

    python scripts/export_generated_web.py
    bash scripts/serve_viewer.sh        # then http://localhost:8000, source menu "Gen: ..."

Per set: web/data/gen_<set>.json (walls in the viewer schema) and, for its "verify" mode,
web/data/verifier_gen_<set>.json registered in web/data/verifier_index.json. Each group's connection
gets a suffix "[req Tr · meas Tm]": requested tier and the tier measured on the plays that GRADE it
(best of K: plays 3-5; one sample and composed boards: 0-2), under the chosen ladder. The wall's
"expect" line shows the request, validity and whether any group near-copies a training group.
Also prints a summary per set and writes outputs/final/generated_sets.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.ladder import group_tiers, load_games, load_ladder  # noqa: E402
from conngen.novelty import board_has_copy  # noqa: E402
from conngen.puzzle import key  # noqa: E402
from conngen.sets import latest_results, read_jsonl  # noqa: E402

SEL, EVAL = {0, 1, 2}, {3, 4, 5}
# set, label, solver/verifier run, grading plays
SETS = [
    ("final_gen2", "Gen: stage 2, all candidates", "final_gen2", SEL),
    ("final_gen2_first", "Gen: stage 2, one sample", "final_gen2", SEL),
    ("final_gen2_selected", "Gen: stage 2, best of K", "final_gen2", EVAL),
    ("final_gen2_comp_selected", "Gen: stage 2, composed", "final_gen2_comp", SEL),
    ("final_gen2_comp_selected_w", "Gen: stage 2, composed (weighted verifier)", "final_gen2_comp", SEL),
    ("final3_gen3", "Gen: stage 3, all candidates", "final3_gen3", SEL),
    ("final3_gen3_selected", "Gen: stage 3, best of K", "final3_gen3", EVAL),
    ("final3_gen3_comp_selected", "Gen: stage 3, composed", "final3_gen3_comp", SEL),
]


def main() -> None:
    ladder = load_ladder(ROOT / "outputs/difficulty/ladder.json")
    web = ROOT / "web" / "data"
    index_path = web / "verifier_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"runs": []}
    summary, sources = {}, {}
    for name, label, run, plays in SETS:
        path = ROOT / "outputs" / "generated" / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path)
        games, res = load_games(run), latest_results(run)
        walls, req_all, meas_all, copies = [], [], [], 0
        for p in rows:
            ts = [t for t, _ in group_tiers(games.get(p["id"], []), ladder, plays)]
            copy = board_has_copy(p)
            copies += copy
            r = res.get(p["id"], {})
            groups = []
            for g, t in zip(p["groups"], ts):
                groups.append({**g, "position": None, "found": None, "named": None,
                               "connection": f"{g['connection']}  [req T{g['requested_tier']} · meas {'T' + str(t) if t else '–'}]"})
                if t:
                    req_all.append(g["requested_tier"])
                    meas_all.append(t)
            req = p["request"]
            walls.append({
                "id": p["id"], "source": "generated", "split": name, "official_split": name, "season": None,
                "episode": None, "board": p["board"], "groups": groups,
                "issues": list(p.get("issues") or []) + (["near-copy of a training group"] if copy else []),
                "expect": f"request {'/'.join('T' + str(t) for t in req['tiers'])}, herrings {req['herrings']}"
                          f" · verifier {r.get('verdict', 'not run')}" + (" · has a near-copy of a training group" if copy else ""),
            })
        (web / f"gen_{name}.json").write_text(json.dumps(walls, ensure_ascii=False))
        (web / f"verifier_gen_{name}.json").write_text(json.dumps({p["id"]: res[p["id"]] for p in rows if p["id"] in res}, ensure_ascii=False))
        index["runs"] = [x for x in index["runs"] if x["name"] != f"gen_{name}"] + [
            {"name": f"gen_{name}", "file": f"verifier_gen_{name}.json", "n": sum(p["id"] in res for p in rows),
             "pass_rate": float(np.mean([res[p["id"]].get("verdict") == "pass" for p in rows if p["id"] in res] or [0])), "created": "export"}]
        sources[f"gen_{name}"] = {"label": label, "file": f"data/gen_{name}.json"}
        words = Counter(key(w) for p in rows for g in p["groups"] for w in g["words"])
        req_all, meas_all = np.array(req_all), np.array(meas_all)
        summary[name] = {
            "label": label, "boards": len(rows), "requests": len({p.get("request_idx", p["id"]) for p in rows}),
            "groups": 4 * len(rows), "distinct_words": len(words),
            "boards_with_near_copy": copies,
            "requested_tier_share": {f"T{t}": float(np.mean(req_all == t)) for t in (1, 2, 3, 4)} if len(req_all) else None,
            "measured_tier_share": {f"T{t}": float(np.mean(meas_all == t)) for t in (1, 2, 3, 4)} if len(meas_all) else None,
            "herrings_requested": dict(Counter(p["request"]["herrings"] for p in rows)),
            "graded_on_plays": sorted(plays),
        }
        print(f"{label:44} boards {len(rows):4}  distinct words {len(words):5}  near-copy boards {copies:4}  -> web/data/gen_{name}.json")
    index_path.write_text(json.dumps(index, indent=2))
    (web / "gen_sources.json").write_text(json.dumps(sources, indent=2))
    out = ROOT / "outputs" / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "generated_sets.json").write_text(json.dumps(summary, indent=2))
    print("-> outputs/final/generated_sets.json; viewer sources: web/data/gen_sources.json")


if __name__ == "__main__":
    main()
