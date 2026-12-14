"""Controls get their expected verdicts when the judges know the true categories."""

from conngen.data.controls import build_controls
from conngen.llm import LLM
from conngen.verifier import VerifierConfig, verify
from fakes import FakeBackend

CTL = {p["id"]: p for p in build_controls()}

# What ideal judges know (true fits on these boards, beyond the setter's groups).
LEXICON = {
    "Fruits": {"Apple", "Banana", "Cherry", "Orange", "Lime", "Mango", "Kiwi", "Plum"},
    "Colours": {"Lime", "Teal", "Magenta", "Crimson", "Orange", "Cherry", "Mustard", "Scarlet", "Peacock", "Plum"},
    "Planets": {"Mars", "Venus", "Saturn", "Neptune"},
    "Dog breeds": {"Poodle", "Beagle", "Boxer", "Collie"},
    "___ball": {"Fire", "Snow", "Base", "Eye", "Hand", "Foot", "Hair"},
    "Body parts": {"Hand", "Nose", "Arm", "Foot", "Eye"},
    "Card games": {"Poker", "Bridge", "Rummy", "Snap"},
    "Trees": {"Oak", "Elm", "Ash", "Pine"},
    "Capital cities": {"Paris", "Rome", "Madrid"},
    "Shades of blue": {"Navy", "Teal", "Cobalt", "Azure"},
    "Chess pieces": {"King", "Queen", "Rook", "Bishop"},
    "Cluedo characters": {"Mustard", "Scarlet", "Peacock", "Plum"},
    "Fish": {"Bass", "Trout", "Perch", "Carp", "Sole"},
    "Parts of a shoe": {"Sole", "Heel", "Tongue", "Eyelet"},
    "Ways to complain": {"Gripe", "Moan", "Whine", "Beef", "Carp"},
}
PROPOSALS = {
    "ctl-hidden-group": [{"connection": "Colours", "words": ["Mustard", "Scarlet", "Peacock", "Orange"]}],
}


def _run(pid):
    backend = FakeBackend(LEXICON, PROPOSALS.get(pid))
    llm = LLM(config={"models": {}}, cache_path=None, backend=backend)
    return verify(CTL[pid], llm, VerifierConfig(judges=["a", "b", "c"], proposer="a"))


def test_controls_build():
    assert len(CTL) >= 5
    assert len({p["expect"] for p in CTL.values()}) >= 5  # different failure reasons
    for p in CTL.values():
        assert sorted(p["board"]) == sorted(w for g in p["groups"] for w in g["words"])
        assert p["board"] != [w for g in p["groups"] for w in g["words"]]


def test_each_control_gets_its_expected_verdict():
    for pid, p in CTL.items():
        r = _run(pid)
        assert r["reason"] == p["expect"], (pid, r["reason"])


def test_hidden_group_control_needs_the_adversary():
    r = _run("ctl-hidden-group")
    assert r["n_solutions_closed"] == 1 and r["n_solutions"] == 2
