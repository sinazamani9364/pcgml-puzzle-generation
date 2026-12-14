"""Misdirection control: does the requested herring level show up in the verified puzzles?

    python scripts/misdirection_control.py [--sets poc_gen poc_qwen8b final_gen2_selected ...]

Every request asks for a herring level (none / low / high); the training labels map the verifier's
red-herring count to a level as none = 0, low = 1-2, high = 3+ (scripts/build_sft.py misdirection).
For each set's VALID puzzles (new verifier rule, outputs/verifier/<set>_v2, else the PoC verdicts):
mean measured red herrings per requested level, exact level match, and Spearman rho between
requested level (0/1/2) and the measured count. Only the first --requests requests of the PoC sets
are used, so they match the stage-2 requests. OCW train walls give the human reference distribution.
Output: outputs/difficulty/misdirection_control.json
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

from conngen.sets import latest_results, puzzles  # noqa: E402
from conngen.stats import spearman  # noqa: E402

LEVELS = ("none", "low", "high")


def level(n: int) -> str:
    return "none" if n == 0 else "low" if n <= 2 else "high"


def verdicts(name: str) -> dict[str, dict]:
    base = name.removesuffix("_selected").removesuffix("_first")
    return latest_results(f"{base}_v2") or latest_results(base)


def request_idx(p: dict) -> int:
    return p["request_idx"] if "request_idx" in p else int(p["id"].split("-")[2])


def analyse(name: str, n_requests: int) -> dict | None:
    path = ROOT / "outputs" / "generated" / f"{name}.jsonl"
    if not path.exists():
        return None
    res = verdicts(name)
    rows = []
    for l in path.read_text().splitlines():
        p = json.loads(l)
        r = res.get(p["id"])
        if "request" not in p:  # teacher seed sets have no request
            return None
        if request_idx(p) >= n_requests or not r or r.get("verdict") != "pass":
            continue
        rows.append((p["request"]["herrings"], len(r.get("red_herrings", []))))
    if not rows:
        return {"valid": 0}
    req = np.array([LEVELS.index(a) for a, _ in rows])
    cnt = np.array([b for _, b in rows])
    meas = np.array([LEVELS.index(level(b)) for _, b in rows])
    return {
        "valid": len(rows),
        "spearman_requested_vs_count": spearman(req, cnt),
        "exact_level_match": float(np.mean(req == meas)),
        "mean_herrings_by_requested": {LEVELS[i]: float(cnt[req == i].mean()) for i in range(3) if (req == i).any()},
        "n_by_requested": {LEVELS[i]: int((req == i).sum()) for i in range(3)},
        "measured_level_share": {lv: float(np.mean(meas == i)) for i, lv in enumerate(LEVELS)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["poc_qwen8b", "poc_gen", "final_gen2_first", "final_gen2_selected"])
    ap.add_argument("--requests", type=int, default=100)
    args = ap.parse_args()

    out: dict = {"requests": args.requests, "sets": {}}
    res = latest_results("ocw_train_v2") or latest_results("ocw_train")
    ocw = [len(r.get("red_herrings", [])) for pid, r in res.items() if pid in puzzles("ocw_train") and r.get("verdict") == "pass"]
    out["ocw_train_reference"] = {"walls": len(ocw), "mean_herrings": float(np.mean(ocw)),
                                  "level_share": {lv: c / len(ocw) for lv, c in Counter(level(n) for n in ocw).items()}}
    print(f"OCW train (valid walls: {len(ocw)}): mean red herrings {np.mean(ocw):.2f}; levels "
          + "  ".join(f"{lv} {out['ocw_train_reference']['level_share'].get(lv, 0):.0%}" for lv in LEVELS))
    print(f"\n{'set':22} {'valid':>5} {'rho':>6} {'exact':>6}   mean herrings when asked none / low / high")
    for name in args.sets:
        a = analyse(name, args.requests)
        if a is None:
            print(f"{name:22} (not generated yet)")
            continue
        out["sets"][name] = a
        if not a["valid"]:
            print(f"{name:22} {0:5d}")
            continue
        m = a["mean_herrings_by_requested"]
        print(f"{name:22} {a['valid']:5d} {a['spearman_requested_vs_count']:6.3f} {a['exact_level_match']:6.2f}   "
              + " / ".join(f"{m[lv]:.2f} (n={a['n_by_requested'][lv]})" if lv in m else "-" for lv in LEVELS))
    dest = ROOT / "outputs" / "difficulty" / "misdirection_control.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"\n-> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
