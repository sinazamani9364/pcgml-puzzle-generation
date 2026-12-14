"""Extra votes on every intended group of a verifier set, for re-deciding verdicts offline.

    python scripts/extra_votes.py --models llama70 --sets ocw_validation ocw_test perturb poc_gen
    python scripts/extra_votes.py --models qwen32 gemma27 mistral24 --fair-only --sets ...

Per puzzle and model:
  member  the judge prompt (anchored, with reasons, same word order as the verifier) on each of
          the four intended columns -> the board words the model says fit
  fair    judge_fair on each intended group: is it a fair, specific category whose four words
          really share the link? (the check the verifier applies to proposed hidden groups)
Output: outputs/verifier/<set>/extra_votes.jsonl, one line per (id, model); --resume by default.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.llm import LLM  # noqa: E402
from conngen.llm.fake import FakeBackend  # noqa: E402
from conngen.puzzle import key  # noqa: E402
from conngen.sets import puzzles, results  # noqa: E402
from conngen.verifier.judge import judge_fair, vote_column  # noqa: E402


def one(llm: LLM, model: str, p: dict, fair_only: bool) -> dict:
    out: dict = {"id": p["id"], "model": model}
    if not fair_only:
        shown = list(p["board"])
        random.Random(f"judge:{p['id']}").shuffle(shown)
        member = []
        for g in p["groups"]:
            cells = vote_column(llm, [model], g["connection"], shown, g["words"], reasons=True)
            if any(c["n_judges"] == 0 for c in cells.values()):
                return {**out, "error": "member vote failed"}
            member.append(sorted(k for k, c in cells.items() if c["votes"]))
        out["member"] = member
    fair = [judge_fair(llm, model, g["connection"], g["words"]) for g in p["groups"]]
    if any(f is None for f in fair):
        return {**out, "error": "fair vote failed"}
    out["fair"] = fair
    out["fair_only"] = fair_only
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="verifier sets, or outputs/generated/<name> candidate sets")
    ap.add_argument("--all-puzzles", action="store_true", help="vote on every puzzle of the set, verified or not")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--fair-only", action="store_true")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N puzzles per set (smoke tests)")
    ap.add_argument("--suffix", default="", help="smoke runs: read <set><suffix> / <set>_rescue<suffix> results, "
                    "write extra_votes<suffix>.jsonl")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("extra_votes")

    for name in args.sets:
        res = results(name, args.suffix)
        ps = [p for pid, p in puzzles(name).items()
              if (args.all_puzzles and not p.get("issues")) or (pid in res and res[pid].get("reason") != "invalid_board")]
        if args.limit:
            ps = ps[: args.limit]
        suffix = args.suffix or ("_dry" if args.dry_run else "")
        path = ROOT / "outputs" / "verifier" / name / f"extra_votes{suffix}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)  # perturb has no folder until its own run
        done = set()
        if path.exists():
            for l in path.read_text().splitlines():
                r = json.loads(l)
                if "error" not in r and (args.fair_only or not r.get("fair_only")):
                    done.add((r["id"], r["model"]))
        tasks = [(m, p) for p in ps for m in args.models if (p["id"], m) not in done]
        log.info("%s: %d puzzles x %d models, %d to do", name, len(ps), len(args.models), len(tasks))
        if not tasks:
            continue
        llm = LLM(cache_path=None, backend=FakeBackend.from_puzzles(ps)) if args.dry_run else LLM()
        lock = threading.Lock()
        with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(one, llm, m, p, args.fair_only) for m, p in tasks]
            for n, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                with lock:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                if n % 100 == 0 or n == len(tasks):
                    log.info("%s: %d/%d", name, n, len(tasks))


if __name__ == "__main__":
    main()
