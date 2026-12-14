"""Write the verifier control puzzles (src/conngen/data/controls.py).

    python scripts/make_controls.py

Outputs data/controls/controls.jsonl (verifier input) and web/data/controls.json (viewer).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.data.controls import build_controls  # noqa: E402


def main() -> None:
    controls = build_controls()
    out = ROOT / "data" / "controls"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "controls.jsonl", "w", encoding="utf-8") as f:
        for p in controls:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    web = ROOT / "web" / "data"
    web.mkdir(parents=True, exist_ok=True)
    (web / "controls.json").write_text(json.dumps(controls, ensure_ascii=False))
    for p in controls:
        print(f"{p['id']:24} expect {p['expect']:17} issues={p['issues']}")


if __name__ == "__main__":
    main()
