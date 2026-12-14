"""Puzzle sets that have verifier runs: input file and proposer samples used for each."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OCW = "data/processed/ocw.jsonl"
SETS: dict[str, tuple[str, int]] = {
    "ocw_train": (OCW, 3),
    "ocw_validation": (OCW, 3),
    "ocw_test": (OCW, 3),
    "perturb": ("data/controls/perturb.jsonl", 1),
    "seed1": ("outputs/generated/seed1.jsonl", 1),
    "poc_gen": ("outputs/generated/poc_gen.jsonl", 1),
    "poc_qwen8b": ("outputs/generated/poc_qwen8b.jsonl", 1),
}
GENERATED = ("seed1", "poc_gen", "poc_qwen8b")


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file; an incomplete LAST line (another job still appending) is skipped."""
    lines = path.read_text().splitlines() if path.exists() else []
    out = []
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return out


@lru_cache(maxsize=None)
def _latest(name: str) -> dict[str, dict]:
    """Cached: files do not change while one script runs."""
    out: dict[str, dict] = {}
    for r in read_jsonl(ROOT / "outputs" / "verifier" / name / "results.jsonl"):
        out[r["id"]] = r
    return out


def latest_results(name: str) -> dict[str, dict]:
    """outputs/verifier/<name>/results.jsonl by id (later lines win); {} if absent. A copy."""
    return dict(_latest(name))


def results(name: str, suffix: str = "") -> dict[str, dict]:
    """A set's verifier results, with the rescue re-run (<name>_rescue<suffix>) replacing its puzzles.

    suffix (e.g. "_smoke"): read <name><suffix> if that run exists (sets first verified by a smoke
    test, like perturb), else <name>; the rescue run always carries the suffix.
    """
    out = latest_results(f"{name}{suffix}") if suffix and latest_results(f"{name}{suffix}") else latest_results(name)
    out.update({i: r for i, r in latest_results(f"{name}_rescue{suffix}").items() if r.get("verdict") != "error"})
    return out


@lru_cache(maxsize=None)
def _puzzles(name: str) -> dict[str, dict]:
    path, _ = SETS.get(name, (f"outputs/generated/{name}.jsonl", 1))  # other names: generated candidates
    ps = [json.loads(l) for l in (ROOT / path).read_text().splitlines() if l.strip()]
    ids = set(latest_results(name)) if path == OCW else None
    return {p["id"]: p for p in ps if ids is None or p["id"] in ids}


def puzzles(name: str) -> dict[str, dict]:
    """A set's puzzles by id (OCW: the walls of that split's verifier run). A copy."""
    return dict(_puzzles(name))


def is_contested(r: dict) -> bool:
    """Failed only on intended words that at least one judge accepted."""
    return r.get("reason") == "intended_fails" and all(c["votes"] >= 1 for c in r.get("failing_cells", []))


def extra_votes(name: str, suffix: str = "") -> dict[str, dict[str, dict]]:
    """id -> model -> merged row of outputs/verifier/<name>/extra_votes<suffix>.jsonl (scripts/extra_votes.py);
    a member+fair row and a fair-only row of the same model merge, failed rows are skipped."""
    out: dict[str, dict[str, dict]] = {}
    for r in read_jsonl(ROOT / "outputs" / "verifier" / name / f"extra_votes{suffix}.jsonl"):
        if "error" in r:
            continue
        prev = out.setdefault(r["id"], {}).get(r["model"], {})
        out[r["id"]][r["model"]] = {**prev, **r}
    return out
