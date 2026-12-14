"""Choose the verifier decision rule offline; report it; write re-decided results.

    python scripts/verifier_rules.py [--write]

Inputs: verifier results (+ <set>_rescue re-runs) and outputs/verifier/<set>/extra_votes.jsonl.
Error rates:
  false reject   OCW walls rejected (human-made, published: should pass). Proposal H1: <= 10%
  missed         perturbed walls passed (conngen.data.perturb: should fail)
The rule is chosen on validation (OCW validation walls + their perturbations): lowest false-reject
+ missed, among rules with false reject <= 10% if any. Reported on test. Generated sets get valid
puzzles per 100 requests and how many groups the fairness filter removes.
Output: outputs/verifier/rules_report.json; with --write, outputs/verifier/<set>_v2/results.jsonl
(original result with the new verdict / reason / red herrings) for every set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.sets import GENERATED, SETS, puzzles, results  # noqa: E402
from conngen.verifier.redecide import CURRENT, RULE_PATH, Rule, redecide, save_rule  # noqa: E402

JUDGES = ("qwen32", "gemma27", "mistral24")
SUFFIX = ""  # --suffix: smoke-test outputs (extra_votes<suffix>.jsonl, <set>_rescue<suffix>)


def load_extras(name: str) -> dict[str, dict[str, dict]]:
    """id -> model -> latest complete row (member rows also carry fair; fair-only rows add fair)."""
    out: dict[str, dict[str, dict]] = {}
    path = ROOT / "outputs" / "verifier" / name / f"extra_votes{SUFFIX}.jsonl"
    if path.exists():
        for l in path.read_text().splitlines():
            r = json.loads(l)
            if "error" in r:
                continue
            prev = out.setdefault(r["id"], {}).get(r["model"], {})
            out[r["id"]][r["model"]] = {**prev, **r}
    return out


def decide_set(name: str, rule: Rule) -> dict[str, dict]:
    res, ps, ex = results(name, SUFFIX), puzzles(name), load_extras(name)
    return {pid: redecide(ps[pid], r, ex.get(pid, {}), rule) for pid, r in res.items() if pid in ps}


def rates(rule: Rule, split: str) -> dict:
    ocw = decide_set(f"ocw_{split}", rule)
    pt = decide_set("perturb", rule)
    pp = puzzles("perturb")
    pts = {pid: d for pid, d in pt.items() if pp[pid]["split"] == split}
    valid = [d for d in ocw.values() if d["reason"] != "invalid_board" and d["verdict"] != "error"]
    fr = sum(d["verdict"] == "fail" for d in valid) / max(len(valid), 1)
    missed_by = Counter()
    for pid, d in pts.items():
        missed_by[(pp[pid]["kind"], d["verdict"] == "pass")] += 1
    missed = sum(d["verdict"] == "pass" for d in pts.values()) / max(len(pts), 1)
    return {
        "false_reject": fr,
        "missed": missed,
        "ocw_walls": len(valid),
        "perturbed": len(pts),
        "missed_wrong_member": missed_by[("wrong_member", True)] / max(missed_by[("wrong_member", True)] + missed_by[("wrong_member", False)], 1),
        "missed_swap": missed_by[("swap", True)] / max(missed_by[("swap", True)] + missed_by[("swap", False)], 1),
        "ocw_reasons": dict(Counter(d["reason"] for d in valid)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--suffix", default="", help="read smoke-test outputs; --write goes to <set>_v2<suffix>")
    args = ap.parse_args()
    global SUFFIX
    SUFFIX = args.suffix

    have = {m for s in SETS for row in load_extras(s).values() for m in row}
    extra_models = tuple(m for m in ("llama70",) if m in have)
    fair_models = tuple(m for m in JUDGES + extra_models if m in have)
    rules = [CURRENT]
    for extra, own_min, fair_min in product([(), extra_models], [1, 2, 3], [None, 1, 2, 3, 4]):
        if (not extra and own_min == 3) or (fair_min is not None and (not fair_models or fair_min > len(fair_models))):
            continue
        rules.append(Rule(own_min=own_min, extra=extra, fair_min=fair_min, fair_models=fair_models if fair_min else ()))
    rules = list(dict.fromkeys(rules))

    table = []
    for rule in rules:
        val = rates(rule, "validation")
        table.append((rule, val))
    ok = [(r, v) for r, v in table if v["false_reject"] <= 0.10] or table
    best, best_val = min(ok, key=lambda rv: (rv[1]["false_reject"] + rv[1]["missed"], rv[1]["missed"]))

    report: dict = {"extra_models": extra_models, "fair_models": fair_models, "validation": [], "chosen": best.label}
    print(f"{'rule':48} {'val FR':>7} {'missed':>7}")
    for rule, v in sorted(table, key=lambda rv: rv[1]["false_reject"] + rv[1]["missed"]):
        report["validation"].append({"rule": rule.label, **v})
        print(f"{rule.label:48} {v['false_reject']:7.1%} {v['missed']:7.1%}" + ("   <- chosen" if rule == best else ""))

    report["test"] = {"current": rates(CURRENT, "test"), "chosen": rates(best, "test")}
    print("\nTEST            false reject   missed (wrong member / swap)")
    for k, v in report["test"].items():
        print(f"  {k:8} {v['false_reject']:10.1%} ({v['ocw_walls']} walls)   {v['missed']:.1%} ({v['missed_wrong_member']:.0%} / {v['missed_swap']:.0%}, {v['perturbed']} walls)")

    gen = {}
    for name in GENERATED:
        if not results(name, SUFFIX):
            continue
        n_req = json.loads((ROOT / "outputs" / "generated" / f"{'poc' if name.startswith('poc') else name}_summary.json").read_text())["requests"] if name.startswith("poc") else None
        row = {}
        for label, rule in (("current", CURRENT), ("chosen", best)):
            d = decide_set(name, rule)
            row[label] = {"passed": sum(x["verdict"] == "pass" for x in d.values()),
                          "reasons": dict(Counter("error" if str(x["reason"]).startswith("error") else x["reason"] for x in d.values()))}
            if n_req:
                row[label]["valid_per_100_requests"] = 100 * row[label]["passed"] / n_req
        gen[name] = row
        print(f"{name:12} passed {row['current']['passed']:4} -> {row['chosen']['passed']:4}   {row['chosen']['reasons']}")
    report["generated"] = gen

    if best.fair_min is not None:
        flagged = []
        for name in ("poc_gen", "poc_qwen8b"):
            ps, ex, d = puzzles(name), load_extras(name), decide_set(name, best)
            for pid, x in d.items():
                if x["reason"] == "unfair_group":
                    votes = [sum(bool(ex[pid][m]["fair"][gi]) for m in best.fair_models if m in ex.get(pid, {})) for gi in range(4)]
                    gi = min(range(4), key=lambda i: votes[i])
                    g = ps[pid]["groups"][gi]
                    flagged.append({"set": name, "id": pid, "connection": g["connection"], "words": g["words"], "fair_votes": votes[gi]})
        report["unfair_examples"] = flagged
        print(f"\nfairness filter removed {len(flagged)} PoC puzzles; e.g.")
        for f_ in flagged[:12]:
            print(f"  {f_['connection']}: {', '.join(f_['words'])}  ({f_['fair_votes']}/{len(best.fair_models)} fair)")

    save_rule(best, RULE_PATH.with_name(f"rule{SUFFIX}.json"))
    (ROOT / "outputs" / "verifier" / f"rules_report{SUFFIX}.json").write_text(json.dumps(report, indent=2, default=str))

    if args.write:
        for name in SETS:
            res = results(name, SUFFIX)
            if not res:
                continue
            d = decide_set(name, best)
            out = ROOT / "outputs" / "verifier" / f"{name}_v2{SUFFIX}"
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "results.jsonl", "w", encoding="utf-8") as f:
                for pid, r in res.items():
                    if pid not in d:
                        continue
                    herr = set(d[pid]["red_herrings"])
                    f.write(json.dumps({**r, "verdict": d[pid]["verdict"], "reason": d[pid]["reason"], "rule": best.label,
                                        "red_herrings": [h for h in r.get("red_herrings", []) if h["word"] in herr]
                                        + [{"word": w, "columns": []} for w in herr - {h["word"] for h in r.get("red_herrings", [])}]},
                                       ensure_ascii=False) + "\n")
        print(f"wrote outputs/verifier/<set>_v2{SUFFIX}/results.jsonl")


if __name__ == "__main__":
    main()
