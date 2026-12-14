"""Build the stage-1 fine-tuning set (proposal, "Stage 1: seed fine-tuning").

    python scripts/build_sft.py --seed seed1 --name stage1
    python scripts/build_sft.py --labels ladder --seed seed1 --name stage2 --ocw-copies 1
    python scripts/build_sft.py --labels ladder --seed seed1 poc_gen poc_qwen8b --name stage3 --ocw-copies 1 --balance

--seed also takes generated sets (poc_gen, poc_qwen8b): their VALID puzzles are relabelled with the
tiers and misdirection they measured, not the ones requested (hindsight relabelling), so every
generated puzzle teaches the generator what its own output looks like.

--labels ladder (stage 2): tiers are solver-ladder tiers (outputs/difficulty/ladder.json, from
scripts/ladder_analysis.py) instead of the logistic model's; verdicts and red herrings come from the
re-decided verifier results (outputs/verifier/<set>_v2) when they exist.

Examples (hindsight labels: each puzzle's measured tiers and misdirection):
  - OCW train walls, counted twice: tiers from outputs/difficulty/groups.jsonl, misdirection from
    the verifier's red herrings (outputs/verifier/ocw_train)
  - verified teacher seed: outputs/difficulty/<seed>_scored.jsonl (scripts/score_difficulty.py)
Output: outputs/sft/<name>.jsonl  {"id", "source", "prompt", "completion"} and <name>_stats.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.generate.format import formattable, puzzle_to_output, spec_to_input  # noqa: E402


def misdirection(n: int) -> str:
    return "none" if n == 0 else "low" if n <= 2 else "high"


def example(pid: str, source: str, groups: list[dict], n_herrings: int) -> dict | None:
    """groups carry "tier" and "p_found"; written easiest first."""
    if not formattable(groups):
        return None
    ordered = sorted(groups, key=lambda g: (g["tier"], -g["p_found"]))
    return {
        "id": pid,
        "source": source,
        "prompt": spec_to_input([g["tier"] for g in ordered], misdirection(n_herrings)),
        "completion": puzzle_to_output(ordered),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", nargs="*", default=["seed1"], help="scored seed sets (outputs/difficulty/<name>_scored.jsonl)")
    ap.add_argument("--name", default="stage1")
    ap.add_argument("--ocw-copies", type=int, default=2)
    ap.add_argument("--labels", choices=["model", "ladder"], default="model")
    ap.add_argument("--ladder", type=Path, default=None, help="ladder json (default outputs/difficulty/ladder.json)")
    ap.add_argument("--balance", action="store_true",
                    help="oversample examples with rare tiers (up to --max-copies copies each; see balance())")
    ap.add_argument("--max-copies", type=int, default=3)
    args = ap.parse_args()
    if args.labels == "ladder":
        return main_ladder(args)

    walls = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "processed" / "ocw.jsonl").read_text().splitlines()}
    scored: dict[str, dict[int, dict]] = {}
    for l in (ROOT / "outputs" / "difficulty" / "groups.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["split"] == "train":
            scored.setdefault(r["wall"], {})[r["group"]] = r
    herrings = {}
    for l in (ROOT / "outputs" / "verifier" / "ocw_train" / "results.jsonl").read_text().splitlines():
        r = json.loads(l)
        herrings[r["id"]] = len(r.get("red_herrings", []))

    out, skipped = [], Counter()
    for wid, gs in scored.items():
        w = walls[wid]
        if w.get("issues") or len(gs) != 4:
            skipped["ocw: invalid board"] += 1
            continue
        groups = [{**g, "tier": gs[i]["tier"], "p_found": gs[i]["p_found"]} for i, g in enumerate(w["groups"])]
        ex = example(wid, "ocw", groups, herrings.get(wid, 0))
        if ex is None:
            skipped["ocw: unformattable"] += 1
            continue
        out += [ex] * args.ocw_copies

    for name in args.seed:
        for l in (ROOT / "outputs" / "difficulty" / f"{name}_scored.jsonl").read_text().splitlines():
            p = json.loads(l)
            ex = example(p["id"], name, p["groups"], p["n_red_herrings"])
            if ex is None:
                skipped[f"{name}: unformattable"] += 1
                continue
            out.append(ex)

    random.Random(0).shuffle(out)
    dest = ROOT / "outputs" / "sft"
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / f"{args.name}.jsonl", "w", encoding="utf-8") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    stats = {
        "examples": len(out),
        "by_source": dict(Counter(e["source"] for e in out)),
        "skipped": dict(skipped),
        "tiers": dict(sorted(Counter(t for e in out for t in e["prompt"].split("[")[1].split("]")[0].split(", ")).items())),
        "herrings": dict(Counter(e["prompt"].rsplit(": ", 1)[1] for e in out)),
    }
    (dest / f"{args.name}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("\nexample:\n" + out[0]["prompt"] + "\n" + out[0]["completion"])


def main_ladder(args) -> None:
    from conngen.difficulty.ladder import group_tiers, load_games, load_ladder
    from conngen.sets import latest_results

    ladder = load_ladder(args.ladder) if args.ladder else load_ladder()
    out, skipped = [], Counter()

    def verdicts(name: str) -> dict[str, dict]:
        return latest_results(f"{name}_v2") or latest_results(name)

    walls = [json.loads(l) for l in (ROOT / "data" / "processed" / "ocw.jsonl").read_text().splitlines()]
    ocw_games, ocw_res = load_games("ocw"), verdicts("ocw_train")
    for w in walls:
        if w["split"] != "train":
            continue
        if w.get("issues") or len(w["groups"]) != 4:
            skipped["ocw: invalid board"] += 1
            continue
        tiers = group_tiers(ocw_games.get(w["id"], []), ladder)
        if any(t is None for t, _ in tiers):
            skipped["ocw: not played by every rung"] += 1
            continue
        groups = [{**g, "tier": t, "p_found": s} for g, (t, s) in zip(w["groups"], tiers)]
        ex = example(w["id"], "ocw", groups, len(ocw_res.get(w["id"], {}).get("red_herrings", [])))
        if ex is None:
            skipped["ocw: unformattable"] += 1
            continue
        out += [ex] * args.ocw_copies

    for name in args.seed:
        res, games = verdicts(name), load_games(name)
        for l in (ROOT / "outputs" / "generated" / f"{name}.jsonl").read_text().splitlines():
            p = json.loads(l)
            r = res.get(p["id"])
            if not r or r.get("verdict") != "pass":
                continue
            tiers = group_tiers(games.get(p["id"], []), ladder)
            if any(t is None for t, _ in tiers):
                skipped[f"{name}: not played by every rung"] += 1
                continue
            groups = [{**g, "tier": t, "p_found": s} for g, (t, s) in zip(p["groups"], tiers)]
            ex = example(p["id"], name, groups, len(r.get("red_herrings", [])))
            if ex is None:
                skipped[f"{name}: unformattable"] += 1
                continue
            out.append(ex)
    extra = {"labels": "ladder", "ladder": ladder.label, "sets": ["ocw"] + list(args.seed)}
    if args.balance:
        extra["before_balance"] = tier_counts(out)
        out = balance(out, args.max_copies)
        extra["balance"] = f"rare-tier examples oversampled, <= {args.max_copies} copies"
    write(out, skipped, args.name, extra)


def tier_counts(out: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(t for e in out for t in e["prompt"].split("[")[1].split("]")[0].split(", ")).items()))


def balance(out: list[dict], max_copies: int) -> list[dict]:
    """Hindsight labels follow what the puzzles turned out to be, so some tiers are rare (OCW groups
    are mostly T4, generated ones mostly T1). Each example gets copies in proportion to the mean
    inverse frequency of its four tiers (relative to the average example), rounded, 1..max_copies:
    examples made of common tiers stay single, those carrying rare tiers are repeated."""
    freq = tier_counts(out)
    tiers = [e["prompt"].split("[")[1].split("]")[0].split(", ") for e in out]
    score = [sum(1 / freq[t] for t in ts) / len(ts) for ts in tiers]
    mean = sum(score) / len(score)
    res = []
    for e, s_ in zip(out, score):
        res += [e] * max(1, min(max_copies, round(s_ / mean)))
    return res


def write(out: list[dict], skipped: Counter, name: str, extra: dict | None = None) -> None:
    random.Random(0).shuffle(out)
    dest = ROOT / "outputs" / "sft"
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    stats = {
        **(extra or {}),
        "examples": len(out),
        "by_source": dict(Counter(e["source"] for e in out)),
        "skipped": dict(skipped),
        "tiers": dict(sorted(Counter(t for e in out for t in e["prompt"].split("[")[1].split("]")[0].split(", ")).items())),
        "herrings": dict(Counter(e["prompt"].rsplit(": ", 1)[1] for e in out)),
    }
    (dest / f"{name}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
