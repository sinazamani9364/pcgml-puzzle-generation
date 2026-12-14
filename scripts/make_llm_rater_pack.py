"""Build the blinded LLM-judge pack: 30 puzzles from the final system for an external solver.

    python scripts/make_llm_rater_pack.py [--set final_gen2_comp_selected] [--n 30] [--seed 0]

Sample: stratified by requested herring level (n/3 each of none/low/high), fixed seed. Blinding: puzzles
are renamed P01..P30 in random order; nothing about requests, tiers, source boards or verifier output is
shown; the solution lists each puzzle's groups in random order as A-D (composed boards store their groups
sorted by tier, which would leak it).

Writes outputs/llm_judge/:
  1_solve_prompt.md       paste first: the 30 boards only; the rater solves them blind
  2_rate_prompt_a.md      paste next, in the same conversation: solutions of P01-P10, rating instructions
  2_rate_prompt_b.md      P11-P20
  2_rate_prompt_c.md      P21-P30
  key.json                PRIVATE (never paste): P-number -> puzzle id, group letter -> group index
Save the rater's JSON answers as outputs/llm_judge/solve.json and rate_a.json, rate_b.json, rate_c.json,
then: python scripts/llm_judge_analysis.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.sets import read_jsonl  # noqa: E402

OUT = ROOT / "outputs" / "llm_judge"

SOLVE = """You are helping evaluate puzzles in the style of the NYT game *Connections*.

Each puzzle below has 16 words. They split into exactly four groups of four words; each group shares a hidden connection (a category, a fill-in-the-blank like "___ CARD", wordplay such as homophones or hidden words, etc.). Some words are deliberately misleading: they seem to fit more than one group.

Solve every puzzle as a strong human player would, from your own knowledge: do not search the web or use tools. For each puzzle:
- give the four groups in the ORDER you would submit them (most confident first),
- name the connection you think each group has,
- give your confidence for each group from 1 (guess) to 5 (certain),
- say which puzzle words, if any, you found genuinely misleading (they seemed to fit a group they are not in, according to your solution).

Answer with ONE JSON code block and nothing else, in exactly this shape (30 entries, one per puzzle, in order):

```json
[
  {{"puzzle": "P01",
    "groups": [
      {{"words": ["w1", "w2", "w3", "w4"], "connection": "...", "confidence": 5}},
      {{"words": ["...", "...", "...", "..."], "connection": "...", "confidence": 4}},
      {{"words": ["...", "...", "...", "..."], "connection": "...", "confidence": 3}},
      {{"words": ["...", "...", "...", "..."], "connection": "...", "confidence": 2}}
    ],
    "misleading_words": ["..."]}}
]
```
Copy every word exactly as written in the puzzle (same spelling and capitalisation); use each of the 16 words exactly once per puzzle.

{boards}
"""

RATE = """Now the intended solutions, for puzzles {first}-{last}. Do not change your earlier answers; judge the puzzles as designed. Use your own knowledge only (no web search or tools).

For each GROUP (labelled A-D; the letters are in random order and say nothing about difficulty), rate:
- "difficulty": 1-4 on the Connections colour scale: 1 = yellow (straightforward, most players get it), 2 = green, 3 = blue, 4 = purple (trickiest: wordplay, obscure knowledge or heavy misdirection). Rate how hard the group is for a typical good human player, in the context of this board.
- "fairness": "fair", "questionable" or "unfair". A group is fair if all four words clearly fit the stated connection and a solver could reasonably deduce it.
- "problems": a list (empty if fair) using only these codes:
  "wrong_member" (a listed word does not really fit the connection),
  "extra_member" (another word on this board fits the connection as well as a listed word),
  "factual_error" (the connection relies on a false fact),
  "vague_connection" (connection too loose to deduce),
  "obscure" (needs knowledge few players have),
  "overlaps_other_group" (its theme overlaps another group's so much that the split is arbitrary).
- "red_herrings": words from OTHER groups on this board that a player could plausibly put in this group.

For each PUZZLE, also give:
- "alternative_solution": true if a different split of the 16 words into four groups would be equally defensible, else false; describe it in "alternative_note" if true.
- "quality": 1-5, would this be acceptable as a published Connections puzzle (1 = clearly not, 3 = borderline, 5 = yes, as is).
- "note": one short sentence on the main issue, or "" if none.

Answer with ONE JSON code block and nothing else, in exactly this shape (one entry per puzzle, in order):

```json
[
  {{"puzzle": "{first}",
    "groups": {{
      "A": {{"difficulty": 2, "fairness": "fair", "problems": [], "red_herrings": ["..."]}},
      "B": {{"difficulty": 4, "fairness": "questionable", "problems": ["obscure"], "red_herrings": []}},
      "C": {{"difficulty": 1, "fairness": "fair", "problems": [], "red_herrings": []}},
      "D": {{"difficulty": 3, "fairness": "unfair", "problems": ["extra_member"], "red_herrings": ["..."]}}
    }},
    "alternative_solution": false, "alternative_note": "", "quality": 4, "note": ""}}
]
```

{solutions}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="final_gen2_comp_selected")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = read_jsonl(ROOT / "outputs" / "generated" / f"{args.set}.jsonl")
    pick = []
    for level in ("none", "low", "high"):
        pool = sorted((p for p in rows if p["request"]["herrings"] == level), key=lambda p: p["id"])
        pick += rng.sample(pool, args.n // 3)
    rng.shuffle(pick)

    OUT.mkdir(parents=True, exist_ok=True)
    key, boards, sols = {}, [], []
    for i, p in enumerate(pick, 1):
        pid = f"P{i:02d}"
        order = list(range(4))
        rng.shuffle(order)
        letters = {"ABCD"[k]: gi for k, gi in enumerate(order)}
        key[pid] = {"id": p["id"], "set": args.set, "letters": letters}
        boards.append(f"### {pid}\n" + " | ".join(p["board"]))
        lines = [f"### {pid}", "Board: " + " | ".join(p["board"])]
        for letter, gi in letters.items():
            g = p["groups"][gi]
            lines.append(f"{letter}. {g['connection']}: " + ", ".join(g["words"]))
        sols.append("\n".join(lines))

    (OUT / "1_solve_prompt.md").write_text(SOLVE.format(boards="\n\n".join(boards)))
    for part, lo in zip("abc", range(0, len(pick), 10)):
        chunk = sols[lo: lo + 10]
        (OUT / f"2_rate_prompt_{part}.md").write_text(
            RATE.format(first=f"P{lo + 1:02d}", last=f"P{lo + len(chunk):02d}", solutions="\n\n".join(chunk)))
    (OUT / "key.json").write_text(json.dumps({"set": args.set, "seed": args.seed, "puzzles": key}, indent=2))
    print(f"{len(pick)} puzzles from {args.set} -> {OUT.relative_to(ROOT)}/ (1_solve_prompt.md, 2_rate_prompt_[abc].md, key.json)")


if __name__ == "__main__":
    main()
