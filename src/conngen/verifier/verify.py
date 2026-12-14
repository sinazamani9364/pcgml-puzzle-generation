"""Uniqueness verifier (co-headline contribution 1).

A puzzle passes only if exactly one complete solution exists, it is the
intended one, and that still holds after an adversarial search adds the
hidden groups it can find.

    1. Fit table: 16 words x 4 intended columns. Each cell gets a judge vote
       (0-3) and, for wordplay categories, a code check. Ticked = votes >= 2
       OR code says yes.
    2. Exact cover over the table. 0 solutions containing the intended one
       -> "intended_fails"; >= 2 -> "ambiguous".
    3. Adversarial search: proposed groups become new columns when all four
       of their words are ticked. Recount: a second solution -> "ambiguous_hidden";
       otherwise the accepted columns are false groups (misdirection, kept).
    4. Outputs: verdict, reason, red herrings (words ticked in >= 2 columns),
       false groups, the full fit table.

Limit (to state in the paper): the verifier bounds the risk of a hidden
alternative; it cannot prove none exists. Its errors trace back to judge errors.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from conngen.llm import LLM
from conngen.puzzle import board_keys, display_map, intended_partition, key
from conngen.verifier import exact_cover
from conngen.verifier.judge import judge_fair, vote_column
from conngen.verifier.proposer import propose
from conngen.verifier.wordplay import WordplaySpec, fits, parse_category


@dataclass
class VerifierConfig:
    judges: list[str] = field(default_factory=lambda: ["qwen32", "gemma27", "mistral24"])
    proposer: str = "qwen32"
    # Tick thresholds (votes out of len(judges)), set from the 40-wall OCW pilot (job 175926):
    # judges say "yes" to 5-10% of non-member cells, so a word only joins ANOTHER group's
    # column when all judges agree; its own group needs a majority.
    vote_threshold: int = 2  # a word in its own (intended) group
    other_threshold: int = 3  # any other word, and every cell of a proposed column
    # "anchored": members of the setter's group are judged in the 4-example call. "holdout" judges
    # them with only the other half of the group as examples (judge.HOLDOUT_TEMPLATE); with reasons
    # on, holdout still passed 0/40 OCW walls vs 31/40 anchored, at equal control accuracy (job 177789).
    member_check: str = "anchored"
    judge_reasons: bool = True  # judges write a short "why" before each yes/no (judge.REASONS_INSTRUCTION)
    # A proposed group whose words all fit must also be judged a fair, specific category by this
    # many judges. Replaces a board-fit cap (<= 5 words), which passed OCW pilot2 40/40 but also
    # discarded a real hidden "Colours" group that fit 7 words (control job 176836).
    fair_threshold: int = 2
    max_proposal_fit: int | None = None  # optional extra cap on board fit; None = off
    use_wordplay: bool = True
    adversarial: bool = True
    proposer_samples: int = 3
    proposals_per_sample: int = 5
    proposer_temperature: float = 0.8
    adversarial_when_failed: bool = False  # skip step 3 when step 2 already rejects
    # Also run step 3 when step 2 rejects only because of contested cells (an intended word with
    # >= 1 judge vote but under the threshold), so a later re-decision with a tie-breaking judge
    # (conngen.verifier.redecide) has the hidden-group search it needs.
    adversarial_when_contested: bool = False
    solution_limit: int = 50
    # "anchored": judges of an intended column see the setter's four words as examples of the
    # connection's sense. "blind": connection name only. Proposed columns are always judged
    # blind: shown the proposer's four, judges accepted 89% of proposals in the pilot.
    judge_mode: str = "anchored"

    @classmethod
    def from_llm(cls, llm: LLM, **overrides) -> "VerifierConfig":
        base = {}
        if "judges" in llm.roles:
            base["judges"] = list(llm.roles["judges"])
        if "proposer" in llm.roles:
            base["proposer"] = llm.roles["proposer"]
        base.update(overrides)
        return cls(**base)


def _build_column(
    llm: LLM,
    cfg: VerifierConfig,
    name: str,
    words: list[str],
    kind: str,
    group: int | None,
    proposed_words=None,
    examples: list[str] | None = None,
    order_seed: str = "",
) -> dict:
    spec: WordplaySpec | None = parse_category(name) if cfg.use_wordplay else None
    # Never group order. One order per wall (not per column), so every request for the wall
    # shares one guided-JSON schema and vLLM compiles its grammar once.
    shown = list(words)
    random.Random(f"judge:{order_seed}").shuffle(shown)
    anchored = cfg.judge_mode == "anchored" and kind == "intended"
    votes = vote_column(llm, cfg.judges, name, shown, examples if anchored else None, reasons=cfg.judge_reasons)
    own = {key(w) for w in examples or []} if kind == "intended" else set()

    # Held-out member votes: split the group in two halves; each half's words take their votes
    # from the call whose examples are the OTHER half.
    member_votes: dict[str, dict] = {}
    if anchored and cfg.member_check == "holdout" and examples and len(examples) == 4:
        group = list(examples)
        random.Random(f"halves:{order_seed}:{name}").shuffle(group)
        halves = (group[:2], group[2:])
        for shown_half, judged_half in ((halves[0], halves[1]), (halves[1], halves[0])):
            hv = vote_column(llm, cfg.judges, name, shown, shown_half, holdout=True, reasons=cfg.judge_reasons)
            for w in judged_half:
                member_votes[key(w)] = hv[key(w)]

    cells = {}
    for w in words:
        k = key(w)
        code = fits(spec, w) if spec else None
        v = member_votes.get(k) or votes[k]
        need = min(cfg.vote_threshold if k in own else cfg.other_threshold, max(v["n_judges"], 1))
        mine = k in own or k in {key(x) for x in proposed_words or []}
        cells[k] = {
            "votes": v["votes"],
            "n_judges": v["n_judges"],
            "by_model": v["by_model"],
            # Reasons only where they matter (keeps exports small): any yes, or the column's own words.
            **({"why": v["why"]} if v.get("why") and (v["votes"] or mine) else {}),
            "code": code,
            "ticked": v["votes"] >= need or code is not None,
        }
        if k in member_votes:
            cells[k]["holdout"] = True
            cells[k]["anchored_votes"] = votes[k]["votes"]
    col = {
        "name": name,
        "kind": kind,
        "group": group,
        "spec": asdict(spec) if spec else None,
        "cells": cells,
    }
    if proposed_words is not None:
        col["proposed_words"] = list(proposed_words)
    return col


def _ticked(col: dict) -> set[str]:
    return {k for k, c in col["cells"].items() if c["ticked"]}


def _count(words: list[str], cols: list[dict], limit: int):
    return exact_cover.solve(words, {f"{i}:{c['name']}": _ticked(c) for i, c in enumerate(cols)}, limit=limit)


def verify(puzzle: dict, llm: LLM, cfg: VerifierConfig | None = None) -> dict:
    cfg = cfg or VerifierConfig.from_llm(llm)
    words = list(puzzle["board"])
    keys = board_keys(puzzle)
    show = display_map(puzzle)
    result: dict = {"id": puzzle.get("id"), "verdict": "fail"}

    if len(keys) != 16 or len(set(keys)) != 16 or len(puzzle["groups"]) != 4:
        result.update(reason="invalid_board", detail="board must have 16 distinct words in 4 groups")
        return result
    # The judges' JSON schema uses the words as property names; a quote or backslash in one makes
    # xgrammar fail to compile it, which kills the vLLM engine for every later request (job 333070:
    # '"CRAAAASH!"' took down all three judges). Such a word is not a valid board word anyway.
    if any(c in w for g in puzzle["groups"] for w in g["words"] for c in '"\\'):
        result.update(reason="invalid_board", detail="word contains a quote or backslash")
        return result
    # A word with no letter or digit (a bare symbol such as '£' or '$') makes Mistral's xgrammar reject
    # every token (smoke 334257: board final-gen2-0089-c0, 150+ retries, ~10 min per pass, never verified).
    if any(not any(ch.isalnum() for ch in w) for g in puzzle["groups"] for w in g["words"]):
        result.update(reason="invalid_board", detail="word has no letter or digit")
        return result

    intended = intended_partition(puzzle)

    # 1. Fit table over the intended columns.
    cols = llm.map(
        lambda gi: _build_column(
            llm, cfg, puzzle["groups"][gi]["connection"], words, "intended", gi,
            examples=puzzle["groups"][gi]["words"], order_seed=str(puzzle.get("id")),
        ),
        range(4),
        max_workers=4,
    )

    # 2. Closed-world count.
    sols = _count(keys, cols, cfg.solution_limit)
    result["n_solutions_closed"] = len(sols)
    failing = [
        {"group": gi, "word": show[k], "votes": cols[gi]["cells"][k]["votes"]}
        for gi, g in enumerate(puzzle["groups"])
        for k in (key(w) for w in g["words"])
        if not cols[gi]["cells"][k]["ticked"]
    ]
    result["failing_cells"] = failing
    reason = None
    if intended not in sols:
        reason = "intended_fails"
    elif len(sols) > 1:
        reason = "ambiguous"

    # 3. Adversarial search.
    proposals: list[dict] = []
    contested = reason == "intended_fails" and all(c["votes"] >= 1 for c in failing)
    if cfg.adversarial and (reason is None or cfg.adversarial_when_failed or (cfg.adversarial_when_contested and contested)):
        proposals = propose(
            llm, cfg.proposer, puzzle, cfg.proposer_samples, cfg.proposals_per_sample, cfg.proposer_temperature
        )
        new_cols = llm.map(
            lambda p: _build_column(
                llm, cfg, p["connection"], words, "proposed", None, p["words"],
                examples=[show[w] for w in p["words"]], order_seed=str(puzzle.get("id")),
            ),
            proposals,
            max_workers=8,
        )
        for col in new_cols:
            fit = _ticked(col)
            col["n_fit"] = len(fit)
            col["too_broad"] = cfg.max_proposal_fit is not None and len(fit) > cfg.max_proposal_fit
            col["fits"] = set(col["proposed_words"]) <= fit
        # Fairness vote, only for proposals whose four words all fit (the rest cannot matter).
        fair_cols = [c for c in new_cols if c["fits"] and not c["too_broad"]]
        fair = llm.map(
            lambda c: [
                judge_fair(llm, m, c["name"], [show[w] for w in c["proposed_words"]]) for m in cfg.judges
            ],
            fair_cols,
            max_workers=8,
        )
        for c, votes_ in zip(fair_cols, fair):
            c["fair_votes"] = sum(bool(x) for x in votes_)
            c["fair_by_model"] = {m: x for m, x in zip(cfg.judges, votes_) if x is not None}
            c["fair"] = c["fair_votes"] >= cfg.fair_threshold
        for col in new_cols:
            col["accepted"] = col["fits"] and not col["too_broad"] and col.get("fair", False)
        cols = cols + new_cols
        accepted = [c for c in cols if c["kind"] == "intended" or c.get("accepted")]
        sols = _count(keys, accepted, cfg.solution_limit)
        if reason is None and (intended not in sols or len(sols) > 1):
            reason = "ambiguous_hidden"

    result["n_solutions"] = len(sols)
    result["n_proposals"] = len(proposals)

    # Alternatives and the words that allow the swap.
    alts = [p for p in sols if p != intended][:5]
    result["alternatives"] = [
        {
            "groups": [sorted(show[w] for w in g) for g in sorted(p, key=lambda g: sorted(g))],
            "swap_words": [show[w] for w in exact_cover.swap_words(intended, p)],
        }
        for p in alts
    ]

    # 4. Red herrings and false groups (over intended + accepted proposed columns).
    live = [c for c in cols if c["kind"] == "intended" or c.get("accepted")]
    herrings = []
    for k in keys:
        hits = [c for c in live if c["cells"][k]["ticked"]]
        if len(hits) >= 2:
            herrings.append(
                {
                    "word": show[k],
                    "columns": [
                        {"name": c["name"], "kind": c["kind"], "votes": c["cells"][k]["votes"], "code": c["cells"][k]["code"]}
                        for c in hits
                    ],
                }
            )
    result["red_herrings"] = herrings
    result["false_groups"] = [
        {"connection": c["name"], "words": [show[w] for w in c["proposed_words"]]}
        for c in cols
        if c["kind"] == "proposed" and c.get("accepted")
    ]

    # Fit table with board spellings for the viewer / analysis.
    result["columns"] = [
        {**c, "cells": {show[k]: v for k, v in c["cells"].items()}, **({"proposed_words": [show[w] for w in c["proposed_words"]]} if "proposed_words" in c else {})}
        for c in cols
    ]
    result["reason"] = reason or "ok"
    result["verdict"] = "pass" if reason is None else "fail"

    # A judge call that errored (server down, cache locked) leaves a cell short of votes, which
    # would read as "no". Mark the puzzle as an error instead so --resume redoes it (jobs 191705/6).
    n_j = len(cfg.judges)
    missing = sum(max(n_j - cell["n_judges"], 0) for c in cols for cell in c["cells"].values())
    missing += sum(n_j - len(c["fair_by_model"]) for c in cols if "fair_by_model" in c)
    if missing:
        result.update(verdict="error", reason="incomplete", missing_votes=missing, reason_if_complete=reason or "ok")
    return result
