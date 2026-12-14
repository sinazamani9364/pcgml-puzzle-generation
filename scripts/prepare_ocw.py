"""Normalize OCW (+ variants), apply the project re-split, and write outputs.

Writes:
  data/processed/ocw.jsonl            one normalized wall per line (all 618)
  data/processed/ocw_label_stats.json week-1 label checks
  web/data/<source>.json              viewer copies (ocw, ocw_randomized, ocw_wordnet)

Usage: python scripts/prepare_ocw.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.data.ocw import (  # noqa: E402
    label_stats,
    load_ocw,
    load_ocw_randomized,
    load_ocw_wordnet,
)


def main() -> None:
    processed = ROOT / "data" / "processed"
    web_data = ROOT / "web" / "data"
    processed.mkdir(parents=True, exist_ok=True)
    web_data.mkdir(parents=True, exist_ok=True)

    ocw = load_ocw()
    with open(processed / "ocw.jsonl", "w", encoding="utf-8") as f:
        for w in ocw:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")

    stats = label_stats(ocw)
    (processed / "ocw_label_stats.json").write_text(json.dumps(stats, indent=2))

    sources = {
        "ocw": ocw,
        "ocw_randomized": load_ocw_randomized(),
        "ocw_wordnet": load_ocw_wordnet(),
    }
    for name, walls in sources.items():
        (web_data / f"{name}.json").write_text(json.dumps(walls, ensure_ascii=False))
        print(f"{name}: {len(walls)} walls")

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
