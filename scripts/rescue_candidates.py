"""List puzzles that failed only on contested cells, for the rescue re-run (adversarial search).

    python scripts/rescue_candidates.py

Writes, per set: outputs/verifier/<set>/rescue_ids.txt, and for generated sets
outputs/generated/<set>_cand.jsonl = passed + contested puzzles (what the solver ladder must play).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.sets import GENERATED, SETS, is_contested, latest_results, puzzles  # noqa: E402


def main() -> None:
    for name in SETS:
        if name == "perturb":
            continue  # verified fresh with --adversarial-when-contested
        res = latest_results(name)
        ids = [i for i, r in res.items() if is_contested(r)]
        (ROOT / "outputs" / "verifier" / name / "rescue_ids.txt").write_text("\n".join(ids) + "\n")
        line = f"{name:15} {len(res):4} puzzles  {len(ids):3} contested"
        if name in GENERATED:
            keep = {i for i, r in res.items() if r.get("verdict") == "pass"} | set(ids)
            ps = puzzles(name)
            with open(ROOT / "outputs" / "generated" / f"{name}_cand.jsonl", "w", encoding="utf-8") as f:
                for pid, p in ps.items():
                    if pid in keep:
                        f.write(json.dumps(p, ensure_ascii=False) + "\n")
            line += f"  -> {len(keep)} to play"
        print(line)


if __name__ == "__main__":
    main()
