"""Run the uniqueness verifier over a set of puzzles.

Examples
  # cluster, model servers already up (see slurm/verify.sh)
  python scripts/run_verifier.py --input data/processed/ocw.jsonl --split train --name ocw_train
  # local plumbing check without a GPU: judges accept exactly the intended words
  python scripts/run_verifier.py --split train --limit 20 --dry-run --name dry

Outputs (outputs/verifier/<name>/)
  results.jsonl   one verifier result per puzzle (appended as they finish; --resume skips done ids)
  summary.json    verdict/reason counts, herring and false-group stats, judge agreement
and, with --export-web, web/data/verifier_<name>.json for the Wall Explorer.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.llm import LLM  # noqa: E402
from conngen.llm.fake import FakeBackend  # noqa: E402
from conngen.verifier import VerifierConfig, verify  # noqa: E402
from conngen.verifier.wordplay import warmup  # noqa: E402


def load_puzzles(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def summarize(results: list[dict]) -> dict:
    n = len(results)
    verdicts = Counter(r["verdict"] for r in results)
    reasons = Counter(r["reason"] for r in results)
    passed = [r for r in results if r["verdict"] == "pass"]

    # Pairwise judge agreement over every judged cell.
    agree: Counter = Counter()
    total: Counter = Counter()
    for r in results:
        for col in r.get("columns", []):
            for cell in col["cells"].values():
                bm = cell["by_model"]
                for a, b in combinations(sorted(bm), 2):
                    total[(a, b)] += 1
                    agree[(a, b)] += bm[a] == bm[b]
    return {
        "n": n,
        "verdicts": dict(verdicts),
        "pass_rate": verdicts["pass"] / n if n else None,
        "reasons": dict(reasons),
        "mean_red_herrings_pass": sum(len(r["red_herrings"]) for r in passed) / len(passed) if passed else None,
        "mean_false_groups_pass": sum(len(r["false_groups"]) for r in passed) / len(passed) if passed else None,
        "failing_cells_total": sum(len(r.get("failing_cells", [])) for r in results),
        "proposals": sum(r.get("n_proposals", 0) for r in results),
        "proposals_all_words_fit": sum(1 for r in results for c in r.get("columns", []) if c.get("fits")),
        "proposals_unfair": sum(1 for r in results for c in r.get("columns", []) if c.get("fair") is False),
        "proposals_accepted": sum(1 for r in results for c in r.get("columns", []) if c.get("accepted")),
        "judge_pair_agreement": {f"{a}~{b}": agree[(a, b)] / total[(a, b)] for (a, b) in total},
        **_controls_summary(results),
    }


def _controls_summary(results: list[dict]) -> dict:
    """For control puzzles (known verdict): which ones the verifier got right."""
    ctl = [r for r in results if "expect" in r]
    if not ctl:
        return {}
    return {
        "controls_as_expected": f"{sum(r['as_expected'] for r in ctl)}/{len(ctl)}",
        "controls": {r["id"]: {"expect": r["expect"], "got": r["reason"], "ok": r["as_expected"]} for r in ctl},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "processed" / "ocw.jsonl")
    ap.add_argument("--split", default="all", help="train | validation | test | all (OCW re-split)")
    ap.add_argument("--ids", default="", help="comma-separated puzzle ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default=None, help="output folder name (default: <input stem>_<split>)")
    ap.add_argument("--workers", type=int, default=16, help="puzzles verified concurrently")
    ap.add_argument("--no-adversarial", action="store_true")
    ap.add_argument("--no-wordplay", action="store_true")
    ap.add_argument("--proposer-samples", type=int, default=3)
    ap.add_argument("--judge-mode", choices=["anchored", "blind"], default="anchored",
                    help="anchored: judges of intended columns see the setter's four words as examples")
    ap.add_argument("--other-threshold", type=int, default=3, help="votes for a word to tick a column not its own")
    ap.add_argument("--max-proposal-fit", type=int, default=0, help="optional cap on a proposal's board fit (0 = off)")
    ap.add_argument("--member-check", choices=["holdout", "anchored"], default="anchored")
    ap.add_argument("--no-judge-reasons", action="store_true", help="bare yes/no judges (no 'why' before the verdict)")
    ap.add_argument("--adversarial-when-contested", action="store_true",
                    help="also search for hidden groups when the only failing cells have >= 1 judge vote")
    ap.add_argument("--ids-file", type=Path, default=None, help="file with one puzzle id per line")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="fake judges; no model servers needed")
    ap.add_argument("--export-web", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run_verifier")

    puzzles = load_puzzles(args.input)
    if args.split != "all":
        puzzles = [p for p in puzzles if p.get("split") == args.split]
    if args.ids or args.ids_file:
        wanted = set(args.ids.split(",")) if args.ids else set()
        if args.ids_file:
            wanted |= {l.strip() for l in args.ids_file.read_text().splitlines() if l.strip()}
        puzzles = [p for p in puzzles if p["id"] in wanted]
    if args.limit:
        puzzles = puzzles[: args.limit]

    name = args.name or f"{args.input.stem}_{args.split}"
    out_dir = ROOT / "outputs" / "verifier" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    done: dict[str, dict] = {}
    if args.resume and results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            done[r["id"]] = r  # later lines win: a redone puzzle is appended after its error
        redo = [i for i, r in done.items() if r["verdict"] == "error"]
        for i in redo:
            del done[i]
        if redo:
            log.info("redoing %d puzzles that ended in an error", len(redo))
    elif results_path.exists():
        results_path.unlink()
    todo = [p for p in puzzles if p["id"] not in done]
    by_id = {p["id"]: p for p in puzzles}
    log.info("%d puzzles (%d already done) -> %s", len(puzzles), len(done), out_dir)

    if args.dry_run:
        llm = LLM(cache_path=None, backend=FakeBackend.from_puzzles(puzzles))
    else:
        llm = LLM()
    cfg = VerifierConfig.from_llm(
        llm,
        adversarial=not args.no_adversarial,
        use_wordplay=not args.no_wordplay,
        proposer_samples=args.proposer_samples,
        judge_mode=args.judge_mode,
        other_threshold=args.other_threshold,
        max_proposal_fit=args.max_proposal_fit or None,
        member_check=args.member_check,
        judge_reasons=not args.no_judge_reasons,
        adversarial_when_contested=args.adversarial_when_contested,
    )
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "input": str(args.input), "verifier": cfg.__dict__}, indent=2, default=str))

    if cfg.use_wordplay and todo:
        t = time.time()
        warmup()  # single-threaded; concurrent first loads of WordNet stall on busy nodes
        log.info("lexical resources loaded in %.1fs", time.time() - t)

    lock = threading.Lock()
    t0 = time.time()
    with open(results_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(verify, p, llm, cfg): p["id"] for p in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            pid = futures[fut]
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                log.exception("verify failed for %s", pid)
                r = {"id": pid, "verdict": "error", "reason": f"error: {type(e).__name__}: {e}", "red_herrings": [], "false_groups": []}
            if "expect" in by_id[pid]:  # control puzzle with a known verdict
                r["expect"] = by_id[pid]["expect"]
                # "fail" (perturbed walls) = any rejection; otherwise the exact reason
                r["as_expected"] = r["verdict"] == "fail" if r["expect"] == "fail" else r["reason"] == r["expect"]
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                done[pid] = r
            if i % 10 == 0 or i == len(todo):
                rate = i / (time.time() - t0)
                log.info("%d/%d  %.2f puzzles/s  calls=%d cache_hits=%d", i, len(todo), rate, llm.stats["calls"], llm.stats["cache_hits"])

    results = [done[p["id"]] for p in puzzles if p["id"] in done]
    summary = summarize(results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if args.export_web:
        export_web(name, results, summary)
        log.info("exported %s to web/data/", name)


def export_web(name: str, results: list[dict], summary: dict) -> None:
    """Write the run for the Wall Explorer and register it in web/data/verifier_index.json."""
    web = ROOT / "web" / "data"
    web.mkdir(parents=True, exist_ok=True)
    (web / f"verifier_{name}.json").write_text(json.dumps({r["id"]: r for r in results}, ensure_ascii=False))
    index_path = web / "verifier_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"runs": []}
    index["runs"] = [r for r in index["runs"] if r["name"] != name] + [
        {"name": name, "file": f"verifier_{name}.json", "n": summary["n"], "pass_rate": summary["pass_rate"], "created": time.strftime("%Y-%m-%d %H:%M")}
    ]
    index_path.write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
