"""Run the LLM solver ladder: every model plays every puzzle N times under Connections rules.

Examples
  # cluster, model servers already up (see slurm/solve.sh)
  python scripts/run_solver.py --models qwen3b llama8b qwen32 --name ocw
  # local plumbing check: a fake player that knows the answer half the time
  python scripts/run_solver.py --limit 10 --dry-run --name dry

Outputs (outputs/solver/<name>/)
  results.jsonl   one game per (puzzle, model, play), appended as they finish; --resume skips done
                  games and redoes games that ended in an error
  summary.json    per model: win rate, mean groups found / mistakes, find rate by human solve order
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.features import human_labels  # noqa: E402
from conngen.llm import LLM  # noqa: E402
from conngen.puzzle import key  # noqa: E402
from conngen.solver.player import play  # noqa: E402


def load_puzzles(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return list(data.values()) if isinstance(data, dict) else data


def fake_backend(puzzles: list[dict]):
    """Guesses a real group (rarely one away) with p=0.5, else a random four. Plumbing only."""
    groups = {}
    for p in puzzles:
        for g in p["groups"]:
            for w in g["words"]:
                groups[key(w)] = g["words"]

    def backend(model, messages, params):
        prompt = messages[-1]["content"]
        rem = [l[2:] for l in prompt.split("Remaining words:\n", 1)[1].split("\n\n")[0].splitlines()]
        rng = random.Random(params["seed"])
        if rng.random() < 0.5:
            pick = [w for w in rem if key(w) in {key(x) for x in groups[key(rem[0])]}]
        else:
            pick = rng.sample(rem, 4)
        return json.dumps({"connection": "fake", "words": pick[:4]})

    return backend


def summarize(results: list[dict], puzzles: dict[str, dict]) -> dict:
    out: dict = {}
    for m in sorted({r["model"] for r in results}):
        games = [r for r in results if r["model"] == m and "groups" in r]
        by_level: dict[int, list[int]] = {}
        for r in games:
            for g, lab in zip(r["groups"], human_labels(puzzles[r["id"]])):
                if lab["level"] is not None:
                    by_level.setdefault(lab["level"], []).append(int(g["found"] and not g["auto"]))
        out[m] = {
            "games": len(games),
            "errors": sum(1 for r in results if r["model"] == m and "error" in r),
            "win_rate": float(np.mean([r["won"] for r in games])) if games else None,
            "mean_groups_found": float(np.mean([sum(g["found"] for g in r["groups"]) for r in games])) if games else None,
            "mean_mistakes": float(np.mean([r["mistakes"] for r in games])) if games else None,
            "stuck_rate": float(np.mean([r["stuck"] for r in games])) if games else None,
            # Groups the model guessed (not auto-credited), by the human team's solve order.
            "guessed_rate_by_human_level": {
                f"L{k}": round(float(np.mean(v)), 3) for k, v in sorted(by_level.items())
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "processed" / "ocw.jsonl")
    ap.add_argument("--split", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["qwen3b", "llama8b", "qwen32"])
    ap.add_argument("--plays", type=int, default=3)
    ap.add_argument("--name", default="ocw")
    ap.add_argument("--workers", type=int, default=48, help="games played concurrently")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run_solver")

    puzzles = load_puzzles(args.input)
    if args.split != "all":
        puzzles = [p for p in puzzles if p.get("split") == args.split]
    puzzles = [p for p in puzzles if not p.get("issues")]  # e.g. duplicate words: not a playable board
    if args.limit:
        puzzles = puzzles[: args.limit]
    by_id = {p["id"]: p for p in puzzles}

    out_dir = ROOT / "outputs" / "solver" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    done: dict[tuple, dict] = {}
    if args.resume and results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            done[(r["id"], r["model"], r["play"])] = r
        done = {k: r for k, r in done.items() if "error" not in r}
    elif results_path.exists():
        results_path.unlink()

    tasks = [(p, m, i) for p in puzzles for m in args.models for i in range(args.plays) if (p["id"], m, i) not in done]
    random.Random(0).shuffle(tasks)  # mix models so all servers stay busy
    log.info("%d puzzles x %d models x %d plays: %d games to play (%d done) -> %s",
             len(puzzles), len(args.models), args.plays, len(tasks), len(done), out_dir)

    llm = LLM(cache_path=None, backend=fake_backend(puzzles)) if args.dry_run else LLM()

    def one(task):
        p, m, i = task
        try:
            return {"id": p["id"], **play(llm, m, p, play_id=i)}
        except Exception as e:  # noqa: BLE001 - recorded and redone on --resume
            log.warning("game %s/%s/%d failed: %s", p["id"], m, i, e)
            return {"id": p["id"], "model": m, "play": i, "error": f"{type(e).__name__}: {e}"}

    lock = threading.Lock()
    t0 = time.time()
    with open(results_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(one, t) for t in tasks]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                done[(r["id"], r["model"], r["play"])] = r
            if n % 200 == 0 or n == len(tasks):
                log.info("%d/%d games  %.1f games/s  calls=%d", n, len(tasks), n / (time.time() - t0), llm.stats["calls"])

    # Only this run's puzzles: the results file can also hold games of other puzzles (e.g. the
    # candidates not selected, when evaluation plays run on the selected subset).
    summary = summarize([r for r in done.values() if r["id"] in by_id], by_id)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
