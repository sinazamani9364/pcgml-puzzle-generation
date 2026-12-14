"""Generate teacher-seed candidates (proposal Stage 1) for the verifier.

Examples
  # cluster, llama70 up (see slurm/teacher.sh)
  python scripts/generate_teacher.py --n 1200 --name seed1
  # local plumbing check with a fake teacher
  python scripts/generate_teacher.py --n 50 --name dry --dry-run

Outputs (outputs/generated/)
  <name>.jsonl            candidates that pass the cheap checks, in the normalized puzzle schema
                          (split "seed"); next: scripts/run_verifier.py --input this file
  <name>_rejected.jsonl   the rest, with the reason
  <name>_summary.json     counts per reason, spec coverage
Cheap checks: structure (16 distinct words, no word inside another), novelty against OCW (drop if
any group shares >= 3 words with an OCW group), near-duplicates (>= 8 shared words with a kept
puzzle).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.generate.teacher import ask_teacher, sample_spec  # noqa: E402
from conngen.llm import LLM  # noqa: E402
from conngen.puzzle import key  # noqa: E402


def inspiration_pool() -> list[str]:
    from wordfreq import top_n_list

    return [w for w in top_n_list("en", 6000)[500:] if w.isalpha() and len(w) > 3]


def ocw_groups() -> list[frozenset[str]]:
    out = []
    for line in (ROOT / "data" / "processed" / "ocw.jsonl").read_text().splitlines():
        for g in json.loads(line)["groups"]:
            out.append(frozenset(key(w) for w in g["words"]))
    return out


def fake_backend(pool: list[str]):
    def backend(model, messages, params):
        rng = random.Random(params["seed"])
        words = rng.sample(pool, 16)
        groups = [{"connection": f"fake {i}", "words": words[4 * i : 4 * i + 4]} for i in range(4)]
        return json.dumps({"plan": "fake", "categories": [g["connection"] for g in groups], "groups": groups})

    return backend


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200, help="candidates to request")
    ap.add_argument("--model", default="llama70")
    ap.add_argument("--name", default="seed1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("generate_teacher")

    pool = inspiration_pool()
    rng = random.Random(args.seed)
    specs = [sample_spec(rng, pool) for _ in range(args.n)]
    llm = LLM(cache_path=None, backend=fake_backend(pool)) if args.dry_run else LLM()

    def one(i: int):
        pid = f"{args.name}-{i:05d}"
        try:
            return ask_teacher(llm, args.model, specs[i], sample=args.seed * 100_000 + i, pid=pid)
        except Exception as e:  # noqa: BLE001
            log.warning("candidate %s failed: %s", pid, e)
            return {"id": pid, "spec": specs[i], "issues": [f"error: {type(e).__name__}"]}

    with ThreadPoolExecutor(args.workers) as ex:
        cands = list(ex.map(one, range(args.n)))
    log.info("%d candidates generated", len(cands))

    ocw = ocw_groups()
    kept, rejected = [], []
    for c in cands:
        reason = c["issues"][0] if c.get("issues") else None
        if reason is None:
            gsets = [frozenset(key(w) for w in g["words"]) for g in c["groups"]]
            if any(len(g & o) >= 3 for g in gsets for o in ocw):
                reason = "near-copy of an OCW group"
        if reason is None:
            board = {key(w) for w in c["board"]}
            if any(len(board & {key(w) for w in k["board"]}) >= 8 for k in kept):
                reason = "near-duplicate of a kept candidate"
        if reason is None:
            kept.append(c)
        else:
            rejected.append({**c, "reject_reason": reason})

    out = ROOT / "outputs" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.name}.jsonl", "w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(out / f"{args.name}_rejected.jsonl", "w", encoding="utf-8") as f:
        for c in rejected:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    reasons = Counter(r["reject_reason"].split(" inside ")[0] if "inside" in r["reject_reason"] else r["reject_reason"] for r in rejected)
    summary = {
        "requested": args.n,
        "kept": len(kept),
        "rejected": dict(reasons.most_common()),
        "types_kept": dict(Counter(t for c in kept for t in c["spec"]["types"])),
        "herrings_kept": dict(Counter(c["spec"]["herrings"] for c in kept)),
        "llm_calls": llm.stats["calls"],
    }
    (out / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
