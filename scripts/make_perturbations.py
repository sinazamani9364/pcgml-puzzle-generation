"""Write the perturbed-OCW verifier set (conngen.data.perturb).

    python scripts/make_perturbations.py   -> data/controls/perturb.jsonl

Uses OCW validation and test walls (rules are chosen on validation, reported on test). Red herrings
come from the existing verifier runs (outputs/verifier/ocw_<split>/results.jsonl).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.data.perturb import build_perturbations  # noqa: E402
from conngen.puzzle import key  # noqa: E402


def main() -> None:
    walls = [json.loads(l) for l in (ROOT / "data" / "processed" / "ocw.jsonl").read_text().splitlines()]
    herrings: dict[str, set[str]] = {}
    for split in ("validation", "test"):
        for l in (ROOT / "outputs" / "verifier" / f"ocw_{split}" / "results.jsonl").read_text().splitlines():
            r = json.loads(l)
            herrings[r["id"]] = {key(h["word"]) for h in r.get("red_herrings", [])}
    out = build_perturbations(walls, herrings)
    dest = ROOT / "data" / "controls" / "perturb.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(out)} perturbed walls -> {dest}", dict(Counter((p["split"], p["kind"]) for p in out)))


if __name__ == "__main__":
    main()
