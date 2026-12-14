"""Check the outputs of `sbatch --export=ALL,SMOKE=1 slurm/improve.sh`; exit 1 on a problem.

    python scripts/check_smoke.py [suffix]     (default _smoke; _drysmoke for the local dry run)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def main() -> None:
    sfx = sys.argv[1] if len(sys.argv) > 1 else "_smoke"
    problems: list[str] = []
    V, S = ROOT / "outputs" / "verifier", ROOT / "outputs" / "solver"

    ctl = rows(V / f"controls_improve{sfx}" / "results.jsonl")
    print(f"controls: {sum(r.get('as_expected', False) for r in ctl)}/{len(ctl)} as expected")
    if len(ctl) != 6 or any(r["verdict"] == "error" for r in ctl):
        problems.append("controls incomplete or errored")

    for name in (f"perturb{sfx}", f"ocw_test_rescue{sfx}", f"poc_gen_rescue{sfx}"):
        rs = rows(V / name / "results.jsonl")
        errs = [r for r in rs if r["verdict"] == "error"]
        print(f"{name}: {len(rs)} puzzles, reasons {[r['reason'] for r in rs]}, proposals {[r.get('n_proposals') for r in rs]}")
        if not rs or errs:
            problems.append(f"{name}: {len(rs)} results, {len(errs)} errors")
        if "rescue" in name and rs and not any(r.get("n_proposals") for r in rs):
            problems.append(f"{name}: hidden-group search did not run on contested puzzles")

    for name in ("ocw_test", "perturb", "poc_gen"):
        rs = list({(r["id"], r["model"], r.get("fair_only", False)): r for r in rows(V / name / f"extra_votes{sfx}.jsonl")}.values())
        by = {}
        for r in rs:
            by.setdefault(r["model"], []).append(r)
        print(f"extra votes {name}: " + ", ".join(f"{m} {len(v)} ({sum('error' in x for x in v)} errors)" for m, v in sorted(by.items())))
        for m in ("qwen32", "gemma27", "mistral24", "llama70"):
            ok = [x for x in by.get(m, []) if "error" not in x]
            if not ok:
                problems.append(f"extra votes {name}: none from {m}")
            bad = [x for x in by.get(m, []) if "error" in x]
            if bad:
                problems.append(f"extra votes {name}: {m} failed {len(bad)} rows ({bad[0]['error']})")
        l70 = [x for x in by.get("llama70", []) if "member" in x]
        if l70:
            print(f"  llama70 sample: member sizes {[len(g) for g in l70[0]['member']]}, fair {l70[0]['fair']}")
        elif by.get("llama70"):
            problems.append(f"extra votes {name}: llama70 rows have no member votes")

    for name, models in ((f"ocw{sfx}", {"llama70"}), (f"poc_gen{sfx}", {"llama70", "qwen3b", "llama8b", "qwen32"})):
        rs = list({(r["id"], r["model"], r["play"]): r for r in rows(S / name / "results.jsonl")}.values())  # latest per game
        got = {r["model"] for r in rs if "error" not in r}
        errs = [r for r in rs if "error" in r]
        print(f"solver {name}: {len(rs)} games, models {sorted(got)}, {len(errs)} errors")
        if errs:
            print("  first error:", errs[0]["error"][:300])
        if not models <= got:
            problems.append(f"solver {name}: missing {sorted(models - got)}")
        for m in sorted({r["model"] for r in rs}):
            mine = [r for r in rs if r["model"] == m]
            bad = sum("error" in r for r in mine)
            if bad > 0.1 * len(mine):
                problems.append(f"solver {name}: {m} failed {bad}/{len(mine)} games")

    print("\nSMOKE OK" if not problems else "\nSMOKE PROBLEMS:\n  " + "\n  ".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
