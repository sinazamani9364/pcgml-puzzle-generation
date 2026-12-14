"""Write the puzzles of outputs/generated/<name>.jsonl that passed the verifier.

    python scripts/filter_passed.py <name>   -> outputs/generated/<name>_passed.jsonl
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

name = sys.argv[1]
verdict = {}
for line in (ROOT / "outputs" / "verifier" / name / "results.jsonl").read_text().splitlines():
    r = json.loads(line)
    verdict[r["id"]] = r["verdict"]  # later lines win
n = 0
with open(ROOT / "outputs" / "generated" / f"{name}_passed.jsonl", "w", encoding="utf-8") as f:
    for line in (ROOT / "outputs" / "generated" / f"{name}.jsonl").read_text().splitlines():
        if verdict.get(json.loads(line)["id"]) == "pass":
            f.write(line + "\n")
            n += 1
print(f"{n} of {len(verdict)} passed -> outputs/generated/{name}_passed.jsonl")
