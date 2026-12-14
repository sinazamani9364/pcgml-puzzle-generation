"""Why does the verifier reject real OCW walls? Break false rejects down by kind of group.

    python scripts/false_reject_analysis.py

For OCW validation + test walls (human-made, should pass) under the chosen rule
(outputs/verifier/rule.json): the reason for each rejection, and for every intended group whether
its own four words all clear the rule (the group "holds"). Groups are put in rough kinds by their
connection text (keyword heuristic, see KINDS) -- e.g. "___ball" is a blank/compound group, "Hidden
animals" is wordplay. Reports, per kind: groups, share that fail to hold, and the words judges
most often reject. Output: outputs/verifier/false_reject_analysis.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.puzzle import key  # noqa: E402
from conngen.sets import puzzles, results  # noqa: E402
from conngen.verifier.redecide import load_rule, redecide  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from verifier_rules import load_extras  # noqa: E402

KINDS = [
    ("blank / compound", re.compile(r"_|\.\.\.|…|\bprefix|\bsuffix|\bfollow|\bprecede|\bbefore\b|\bafter\b", re.I)),
    ("wordplay", re.compile(r"hidden|anagram|homophone|sound|rhym|letter|spell|backward|revers|minus|\bplus\b|"
                            r"\badd(ed)?\b|remov|contain|abbreviat|initial|palindrom|\bpun|cockney|slang|nato|roman|"
                            r"symbol|\bword|missing|lose|drop|change|start|end", re.I)),
]


def kind(connection: str) -> str:
    for name, rx in KINDS:
        if rx.search(connection):
            return name
    return "meaning / knowledge"


def main() -> None:
    rule = load_rule()
    reasons: Counter = Counter()
    by_kind: dict[str, Counter] = defaultdict(Counter)
    missed_words: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list] = defaultdict(list)
    walls = rejected = 0
    for split in ("validation", "test"):
        name = f"ocw_{split}"
        ps, res, ex = puzzles(name), results(name), load_extras(name)
        for pid, r in res.items():
            p = ps.get(pid)
            if not p or r.get("verdict") == "error" or r.get("reason") == "invalid_board" or "columns" not in r:
                continue
            d = redecide(p, r, ex.get(pid, {}), rule)
            walls += 1
            rejected += d["verdict"] == "fail"
            reasons[d["reason"]] += 1
            for col in r["columns"]:
                if col["kind"] != "intended":
                    continue
                gi = col["group"]
                g = p["groups"][gi]
                k = kind(g["connection"])
                fails = []
                for w, c in col["cells"].items():
                    if key(w) not in {key(x) for x in g["words"]}:
                        continue
                    votes = c["votes"] + sum(key(w) in ex.get(pid, {}).get(m, {}).get("member", [[]] * 4)[gi] for m in rule.extra)
                    if not (votes >= rule.own_min or c.get("code") is not None):
                        fails.append(w)
                by_kind[k]["groups"] += 1
                by_kind[k]["fail"] += bool(fails)
                for w in fails:
                    missed_words[k][w] += 1
                if fails and len(examples[k]) < 6:
                    examples[k].append({"connection": g["connection"], "words": g["words"], "rejected_words": fails})

    print(f"rule: {rule.label}\nOCW validation + test: {walls} walls, {rejected} rejected ({rejected / walls:.1%})")
    print("reasons: " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    total_fail = sum(c["fail"] for c in by_kind.values())
    print(f"\n{'kind of group':22} {'groups':>6} {'fail':>6} {'share of failing groups':>24}")
    out = {"rule": rule.label, "walls": walls, "rejected": rejected, "reasons": dict(reasons), "kinds": {}}
    for k in ("meaning / knowledge", "blank / compound", "wordplay"):
        c = by_kind[k]
        print(f"{k:22} {c['groups']:6d} {c['fail'] / max(c['groups'], 1):6.1%} {c['fail'] / max(total_fail, 1):24.1%}")
        out["kinds"][k] = {"groups": c["groups"], "fail_rate": c["fail"] / max(c["groups"], 1),
                           "share_of_failing_groups": c["fail"] / max(total_fail, 1), "examples": examples[k]}
    for k in ("meaning / knowledge", "blank / compound", "wordplay"):
        print(f"\n{k}: e.g.")
        for e in examples[k][:4]:
            print(f"  {e['connection']}: {', '.join(e['words'])}   rejected: {', '.join(e['rejected_words'])}")
    dest = ROOT / "outputs" / "verifier" / "false_reject_analysis.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n-> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
