"""Load the Only Connect Wall (OCW) dataset into one normalized puzzle schema.

Every puzzle source in this project (OCW, the OCW variants, teacher seed,
generator output) is converted to the same dict shape so the verifier,
difficulty model and viewer can treat them alike:

    {
      "id": str,                 # unique across sources
      "source": str,             # "ocw" | "ocw_randomized" | "ocw_wordnet" | ...
      "season": int | None,
      "episode": int | None,
      "official_split": str | None,   # split from the OCW release
      "split": str | None,            # this project's re-split (OCW only)
      "board": [str] * 16,            # board order as shown to a player
      "groups": [                     # exactly 4
        {
          "id": str,
          "connection": str,
          "words": [str] * 4,
          "position": int,            # 1-4, order in the source file
          "found": 0 | 1 | None,      # human grouping label
          "named": 0 | 1 | None,      # human connection label
        }
      ],
      "issues": [str],                # structural data problems; [] if clean
    }

OCW note: groups are listed in the order the team solved them, and the
fourth group is credited automatically once three are found (no wall has
exactly three groups found). See `label_stats` for the evidence.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

SPLIT_SEED = 20261020
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def _read_dataset(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["dataset"]


def _clean_word(word, source: str) -> str:
    # A few clues were parsed as numbers upstream (e.g. Fellini's "8½" is
    # stored as the float 8.5 in wall 22c1); turn them back into text.
    if isinstance(word, float):
        whole, frac = divmod(word, 1)
        word = f"{int(whole)}½" if frac == 0.5 else (str(int(word)) if frac == 0 else str(word))
    elif not isinstance(word, str):
        word = str(word)
    # WordNet lemmas use underscores for spaces.
    return word.replace("_", " ") if source == "ocw_wordnet" else word


def _normalize_wall(wall: dict, source: str, official_split: str | None) -> dict:
    groups = []
    for pos in range(1, 5):
        g = wall["groups"][f"group_{pos}"]
        hp = g.get("human_performance") or {}
        groups.append(
            {
                "id": g["group_id"],
                "connection": g["gt_connection"],
                "words": [_clean_word(w, source) for w in g["gt_words"]],
                "position": pos,
                "found": hp.get("grouping"),
                "named": hp.get("connection"),
            }
        )
    prefix = "" if source == "ocw" else f"{source}:"
    # OCW lists the words in group order, which gives the answer away (to models and
    # to the viewer). Shuffle deterministically per wall.
    board = [_clean_word(w, source) for w in wall["words"]]
    random.Random(f"board:{wall['wall_id']}").shuffle(board)
    return {
        "id": prefix + wall["wall_id"],
        "source": source,
        "season": wall.get("season"),
        "episode": wall.get("episode"),
        "official_split": official_split,
        "split": None,
        "board": board,
        "groups": groups,
        "issues": find_issues(board, groups),
    }


def find_issues(board: list[str], groups: list[dict]) -> list[str]:
    """Structural problems that make a wall unusable as a clean puzzle.

    Known upstream errors: OCW walls 218d ("Bask" listed twice) and ab09
    (two groups' words mixed up, "Glamour" listed twice).
    """
    issues = []
    if len(board) != 16 or len(groups) != 4 or any(len(g["words"]) != 4 for g in groups):
        issues.append("wrong shape")
    if sorted(board) != sorted(w for g in groups for w in g["words"]):
        issues.append("board does not match groups")
    seen, dupes = set(), set()
    for w in board:
        key = w.casefold()
        (dupes if key in seen else seen).add(key)
    if dupes:
        issues.append("duplicate word: " + ", ".join(sorted(dupes)))
    return issues


def load_ocw(raw_dir: Path = RAW_DIR) -> list[dict]:
    """All 618 OCW walls, tagged with the official split and the project re-split."""
    official = {}
    for split in ("train", "validation", "test"):
        for wall in _read_dataset(raw_dir / "dataset" / f"{split}.json"):
            official[wall["wall_id"]] = split

    walls = [
        _normalize_wall(w, "ocw", official.get(w["wall_id"]))
        for w in _read_dataset(raw_dir / "dataset" / "OCW.json")
    ]
    assign_resplit(walls)
    return walls


def load_ocw_randomized(raw_dir: Path = RAW_DIR) -> list[dict]:
    """OCW-Randomized: test walls rebuilt from groups of different walls (baseline B6 method)."""
    return [
        _normalize_wall(w, "ocw_randomized", "test")
        for w in _read_dataset(raw_dir / "OCW_randomized" / "easy_test.json")
    ]


def load_ocw_wordnet(raw_dir: Path = RAW_DIR) -> list[dict]:
    """OCW-WordNet: walls sampled from WordNet synsets (baseline B7)."""
    out = []
    for split in ("train", "validation", "test"):
        path = raw_dir / "OCW_wordnet" / f"easy_{split}_wordnet.json"
        out.extend(_normalize_wall(w, "ocw_wordnet", split) for w in _read_dataset(path))
    return out


def assign_resplit(walls: list[dict], seed: int = SPLIT_SEED) -> None:
    """Fixed-seed 70/15/15 wall-level split, stratified by season (in place)."""
    by_season: dict[int, list[dict]] = defaultdict(list)
    for w in walls:
        by_season[w["season"]].append(w)

    # Largest-remainder allocation: per-season quotas whose totals hit the
    # global targets exactly (432/93/93 for 618 walls). Plain per-season
    # rounding drifts (431/91/96).
    seasons = sorted(by_season)
    counts: dict[int, dict[str, int]] = {s: {} for s in seasons}
    for split in ("validation", "test"):
        target = round(len(walls) * SPLIT_FRACTIONS[split])
        quotas = {s: len(by_season[s]) * SPLIT_FRACTIONS[split] for s in seasons}
        for s in seasons:
            counts[s][split] = int(quotas[s])
        leftover = target - sum(counts[s][split] for s in seasons)
        for s in sorted(seasons, key=lambda s: (-(quotas[s] - int(quotas[s])), s))[:leftover]:
            counts[s][split] += 1

    rng = random.Random(seed)
    for season in seasons:
        bucket = sorted(by_season[season], key=lambda w: w["id"])
        rng.shuffle(bucket)
        n_val, n_test = counts[season]["validation"], counts[season]["test"]
        for i, w in enumerate(bucket):
            w["split"] = "validation" if i < n_val else "test" if i < n_val + n_test else "train"


def label_stats(walls: list[dict]) -> dict:
    """Week-1 label checks: balance per split, found patterns, found-vs-named."""
    patterns = Counter("".join(str(g["found"]) for g in w["groups"]) for w in walls)
    balance: dict[str, Counter] = defaultdict(Counter)
    for w in walls:
        for g in w["groups"]:
            balance[w["split"]][f"found={g['found']}"] += 1
            balance[w["split"]][f"named={g['named']}"] += 1
    found_named = Counter((g["found"], g["named"]) for w in walls for g in w["groups"])
    return {
        "walls_per_split": dict(Counter(w["split"] for w in walls)),
        "found_patterns": dict(patterns.most_common()),
        "label_balance": {k: dict(v) for k, v in balance.items()},
        "found_vs_named": {f"found={f},named={n}": c for (f, n), c in sorted(found_named.items())},
    }
