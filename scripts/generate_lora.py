"""Sample puzzles from difficulty requests: the fine-tuned generator and the base model (B2).

    python scripts/generate_lora.py --n 200 --name poc --systems gen qwen8b
    python scripts/generate_lora.py --n 100 --name final --systems gen2 --k 4 --retries 3   # generate-and-select

With --k > 1 each request gets k candidates (ids <name>-<system>-<request>-c<j>, fields
request_idx / cand); a candidate that fails the cheap checks is resampled up to --retries times.

Both systems get the same N requests (tiers per group, sorted easiest first, plus a misdirection
level, all uniform). "gen" is the stage-1 LoRA and sees only the input line, as in training;
"qwen8b" is the untuned base with a one-step prompt (proposal baseline B2, Merino et al.'s own
baseline). Qwen3 thinking is off for both.

Outputs (outputs/generated/), per system:
  <name>_<system>.jsonl           puzzles that parse and pass the cheap checks (verifier input);
                                  each group carries its requested tier
  <name>_<system>_rejected.jsonl  the rest with the reason (unparseable, duplicate word, OCW copy)
  <name>_summary.json             counts per system and reason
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

from conngen.generate.format import HERRING_LEVELS, base_messages, finetuned_messages, parse_output, spec_to_input  # noqa: E402
from conngen.generate.teacher import structural_issues  # noqa: E402
from conngen.llm import LLM  # noqa: E402
from conngen.novelty import OCW_ONLY, TRAIN_SETS, near_copy, source_index  # noqa: E402
from conngen.puzzle import key, make_board  # noqa: E402

EXTRA = {"top_p": 0.95, "chat_template_kwargs": {"enable_thinking": False}}


def sample_requests(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [{"tiers": sorted(rng.randint(1, 4) for _ in range(4)), "herrings": rng.choice(HERRING_LEVELS)} for _ in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--name", default="poc")
    ap.add_argument("--systems", nargs="+", default=["gen", "qwen8b"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true", help="fake model that echoes a fixed puzzle")
    ap.add_argument("--k", type=int, default=1, help="candidates per request")
    ap.add_argument("--retries", type=int, default=0, help="resamples of a candidate that fails the cheap checks")
    ap.add_argument("--copy-check", choices=["ocw", "train"], default="ocw",
                    help="train: reject (and resample) groups that near-copy ANY fine-tuning source (conngen.novelty), not just OCW")
    ap.add_argument("--no-cache", action="store_true", help="do not read or write the LLM cache (smoke tests)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("generate_lora")
    requests = sample_requests(args.n, args.seed)

    if args.dry_run:
        def fake(model, messages, params):
            rng = random.Random(params["seed"])
            words = [f"w{rng.randint(0, 10**6)}" for _ in range(16)]
            names = [f"CAT {i}" for i in range(4)]
            return "CATEGORIES: " + " | ".join(names) + "\n" + "\n".join(f"{n}: {', '.join(words[4*i:4*i+4])}" for i, n in enumerate(names))
        llm = LLM(cache_path=None, backend=fake)
    else:
        llm = LLM(cache_path=None) if args.no_cache else LLM()

    copy_idx = source_index(TRAIN_SETS if args.copy_check == "train" else OCW_ONLY)
    summary: dict = {"requests": args.n}
    out_dir = ROOT / "outputs" / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)

    for system in args.systems:
        def one(task: tuple[int, int]):
            i, j = task
            out = None
            for a in range(args.retries + 1):
                # Candidate 0, attempt 0 keeps the PoC's sample id, so k=1 runs reproduce it.
                out = one_attempt(i, j, args.seed * 100_000 + i + 10_000_000 * (j * (args.retries + 1) + a))
                out["attempts"] = a + 1
                if "reject_reason" not in out:
                    break
            return out

        def one_attempt(i: int, j: int, sample: int):
            req = requests[i]
            inp = spec_to_input(req["tiers"], req["herrings"])
            msgs = finetuned_messages(inp) if system.startswith("gen") else base_messages(inp)
            pid = f"{args.name}-{system}-{i:04d}" + (f"-c{j}" if args.k > 1 else "")
            meta = {"request_idx": i, "cand": j} if args.k > 1 else {}
            try:
                text = llm.chat(system, msgs, temperature=args.temperature, max_tokens=400, sample=sample, extra=EXTRA)
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed: %s", pid, e)
                return {"id": pid, **meta, "request": {**req, "input": inp}, "reject_reason": f"error: {type(e).__name__}"}
            groups = parse_output(text)
            base = {"id": pid, **meta, "source": system, "split": "generated", "request": {**req, "input": inp}, "raw": text[:1500]}
            if groups is None:
                return {**base, "reject_reason": "unparseable"}
            groups = [
                {"id": f"{pid}_{j}", "connection": g["connection"], "words": g["words"], "requested_tier": req["tiers"][j],
                 "position": None, "found": None, "named": None}
                for j, g in enumerate(groups)
            ]
            issues = structural_issues(groups)
            if issues:
                return {**base, "groups": groups, "reject_reason": issues[0]}
            if any(near_copy(g["words"], copy_idx) for g in groups):
                reason = "near-copy of an OCW group" if args.copy_check == "ocw" else "near-copy of a training group"
                return {**base, "groups": groups, "reject_reason": reason}
            return {**base, "groups": groups, "board": make_board(groups, seed=pid), "issues": []}

        with ThreadPoolExecutor(args.workers) as ex:
            cands = list(ex.map(one, [(i, j) for i in range(args.n) for j in range(args.k)]))
        kept = [c for c in cands if "reject_reason" not in c]
        rejected = [c for c in cands if "reject_reason" in c]
        name = f"{args.name}_{system}"
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for c in kept:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        with open(out_dir / f"{name}_rejected.jsonl", "w", encoding="utf-8") as f:
            for c in rejected:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        reasons = Counter(("contains another word" if "inside" in c["reject_reason"] else c["reject_reason"]) for c in rejected)
        summary[system] = {"kept": len(kept), "rejected": dict(reasons.most_common()), "k": args.k,
                           "samples_drawn": sum(c.get("attempts", 1) for c in cands)}
        log.info("%s: kept %d / %d  %s", system, len(kept), args.n, dict(reasons))

    (out_dir / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
