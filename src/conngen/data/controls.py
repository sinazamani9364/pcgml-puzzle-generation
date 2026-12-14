"""Verifier controls: hand-made puzzles with a known verdict.

OCW walls are all supposed to pass, so on their own they cannot show that the
verifier rejects anything. These controls are built to fail, each for a
different reason, plus one known-good puzzle. Every verifier job runs them
first and reports whether each got its expected verdict.

    python scripts/make_controls.py   -> data/controls/controls.jsonl, web/data/controls.json
"""

from __future__ import annotations

from conngen.data.ocw import find_issues
from conngen.puzzle import make_board

# id, expected reason, why, groups. Expected verdict is "pass" iff reason == "ok".
CONTROLS: list[dict] = [
    {
        "id": "ctl-ambiguous-swap",
        "expect": "ambiguous",
        "why": "ORANGE and LIME are both fruits and colours, so they can swap groups: "
        "[APPLE, BANANA, CHERRY, LIME] + [ORANGE, TEAL, MAGENTA, CRIMSON] is a second split.",
        "groups": [
            ("Fruits", ["Apple", "Banana", "Cherry", "Orange"]),
            ("Colours", ["Lime", "Teal", "Magenta", "Crimson"]),
            ("Planets", ["Mars", "Venus", "Saturn", "Neptune"]),
            ("Dog breeds", ["Poodle", "Beagle", "Boxer", "Collie"]),
        ],
    },
    {
        "id": "ctl-ambiguous-wordplay",
        "expect": "ambiguous",
        "why": "EYE, FOOT and HAND all complete ___BALL (eyeball, football, handball) and are all "
        "body parts, so they can trade places between the two groups. The code check "
        "(WordNet phrase lookup) should tick them even if the judges do not.",
        "groups": [
            ("___ball", ["Fire", "Snow", "Base", "Eye"]),
            ("Body parts", ["Hand", "Nose", "Arm", "Foot"]),
            ("Card games", ["Poker", "Bridge", "Rummy", "Snap"]),
            ("Trees", ["Oak", "Elm", "Ash", "Pine"]),
        ],
    },
    {
        "id": "ctl-wrong-member",
        "expect": "intended_fails",
        "why": "SYDNEY is not a capital city (Canberra is), so the setter's own group is wrong. "
        "Tests that anchored judges still reject a setter's word.",
        "groups": [
            ("Capital cities", ["Paris", "Rome", "Madrid", "Sydney"]),
            ("Planets", ["Mars", "Venus", "Saturn", "Neptune"]),
            ("Shades of blue", ["Navy", "Teal", "Cobalt", "Azure"]),
            ("Chess pieces", ["King", "Queen", "Rook", "Bishop"]),
        ],
    },
    {
        "id": "ctl-hidden-group",
        "expect": "ambiguous_hidden",
        "why": "Not visible from the intended columns: MUSTARD, SCARLET, PEACOCK and ORANGE are all "
        "colours, and PLUM is a fruit, so [MUSTARD, SCARLET, PEACOCK, ORANGE] + "
        "[BANANA, MANGO, KIWI, PLUM] is a second split. Only the adversarial search can "
        "find the 'Colours' group.",
        "groups": [
            ("Fruits", ["Banana", "Mango", "Kiwi", "Orange"]),
            ("Cluedo characters", ["Mustard", "Scarlet", "Peacock", "Plum"]),
            ("Card games", ["Poker", "Bridge", "Rummy", "Snap"]),
            ("Dog breeds", ["Poodle", "Beagle", "Boxer", "Collie"]),
        ],
    },
    {
        "id": "ctl-duplicate-word",
        "expect": "invalid_board",
        "why": "MARS is both a planet and a chocolate bar and appears twice; a board needs 16 distinct words.",
        "groups": [
            ("Planets", ["Mars", "Venus", "Saturn", "Neptune"]),
            ("Chocolate bars", ["Mars", "Twix", "Bounty", "Galaxy"]),
            ("Card games", ["Poker", "Bridge", "Rummy", "Snap"]),
            ("Trees", ["Oak", "Elm", "Ash", "Pine"]),
        ],
    },
    {
        "id": "ctl-good-sample",
        "expect": "ok",
        "why": "Positive control (the proposal's running example). SOLE is also a fish and CARP also "
        "means to complain, but no second split exists: these are red herrings, not ambiguity.",
        "groups": [
            ("Fish", ["Bass", "Trout", "Perch", "Carp"]),
            ("Parts of a shoe", ["Sole", "Heel", "Tongue", "Eyelet"]),
            ("Ways to complain", ["Gripe", "Moan", "Whine", "Beef"]),
            ("___ball", ["Fire", "Snow", "Eye", "Hair"]),
        ],
    },
]


def build_controls() -> list[dict]:
    """Controls in the normalized puzzle schema (see conngen.data.ocw), plus `expect` and `why`."""
    out = []
    for c in CONTROLS:
        groups = [
            {"id": f"{c['id']}_{i}", "connection": name, "words": list(words), "position": None, "found": None, "named": None}
            for i, (name, words) in enumerate(c["groups"])
        ]
        board = make_board(groups, seed=c["id"])
        out.append(
            {
                "id": c["id"],
                "source": "control",
                "season": None,
                "episode": None,
                "official_split": None,
                "split": "control",
                "board": board,
                "groups": groups,
                "issues": find_issues(board, groups),
                "expect": c["expect"],
                "why": c["why"],
            }
        )
    return out
