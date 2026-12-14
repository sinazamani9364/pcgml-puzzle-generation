import pytest

from conngen.llm import LLM
from conngen.verifier import VerifierConfig, verify
from conngen.verifier.exact_cover import solve, swap_words
from fakes import SAMPLE, SAMPLE_LEXICON, FakeBackend, puzzle

CFG = dict(judges=["a", "b", "c"], proposer="a")


def run(p, lexicon, proposals=None, dissent=None, unfair=None, defer=False, **cfg):
    llm = LLM(config={"models": {}}, cache_path=None, backend=FakeBackend(lexicon, proposals, dissent, unfair, defer))
    return verify(p, llm, VerifierConfig(**{**CFG, **cfg}))


# ---------------------------------------------------------------- exact cover


def test_exact_cover_unique_and_ambiguous():
    words = [f"w{i}" for i in range(16)]
    cols = {f"c{j}": set(words[4 * j : 4 * j + 4]) for j in range(4)}
    assert len(solve(words, cols)) == 1
    # w3 and w4 can trade places.
    cols["c0"].add("w4")
    cols["c1"].add("w3")
    sols = solve(words, cols)
    assert len(sols) == 2
    intended = frozenset(frozenset(words[4 * j : 4 * j + 4]) for j in range(4))
    alt = next(p for p in sols if p != intended)
    assert swap_words(intended, alt) == ["w3", "w4"]


def test_exact_cover_needs_distinct_columns():
    words = [f"w{i}" for i in range(16)]
    # One column ticks everything; three columns are empty -> no solution.
    assert solve(words, {"all": set(words), "x": set(), "y": set(), "z": set()}) == {}


def test_exact_cover_overlap_is_not_ambiguity():
    # SOLE fits FISH and SHOE, but moving it leaves SHOE with three words.
    words = [f"w{i}" for i in range(16)]
    cols = {f"c{j}": set(words[4 * j : 4 * j + 4]) for j in range(4)}
    cols["c0"].add("w4")
    assert len(solve(words, cols)) == 1


# ---------------------------------------------------------------- verifier


def test_sample_puzzle_passes_with_herrings_and_false_group():
    proposals = [{"connection": "BODY PARTS", "words": ["EYE", "HAIR", "HEEL", "TONGUE"]}]
    r = run(SAMPLE, SAMPLE_LEXICON, proposals, use_wordplay=False)
    assert r["verdict"] == "pass", r["reason"]
    assert r["n_solutions"] == 1
    assert {h["word"] for h in r["red_herrings"]} == {"SOLE", "CARP", "EYE", "HAIR", "HEEL", "TONGUE"}
    assert r["false_groups"] == [{"connection": "BODY PARTS", "words": ["EYE", "HAIR", "HEEL", "TONGUE"]}]


def test_fruits_colors_is_ambiguous():
    p = puzzle(
        [
            ("FRUITS", ["APPLE", "BANANA", "GRAPE", "ORANGE"]),
            ("COLORS", ["RED", "BLUE", "TEAL", "LIME"]),
            ("PLANETS", ["MARS", "VENUS", "SATURN", "JUPITER"]),
            ("DOGS", ["POODLE", "BEAGLE", "BOXER", "PUG"]),
        ]
    )
    lex = {
        "FRUITS": {"APPLE", "BANANA", "GRAPE", "ORANGE", "LIME"},
        "COLORS": {"RED", "BLUE", "TEAL", "LIME", "ORANGE"},
        "PLANETS": {"MARS", "VENUS", "SATURN", "JUPITER"},
        "DOGS": {"POODLE", "BEAGLE", "BOXER", "PUG"},
    }
    r = run(p, lex, use_wordplay=False)
    assert r["verdict"] == "fail" and r["reason"] == "ambiguous"
    assert r["n_solutions_closed"] == 2
    assert sorted(r["alternatives"][0]["swap_words"]) == ["LIME", "ORANGE"]


def test_intended_fails_when_word_misses_own_column():
    lex = dict(SAMPLE_LEXICON)
    lex["WAYS TO COMPLAIN"] = {"GRIPE", "MOAN", "WHINE", "CARP"}  # judges reject BEEF
    r = run(SAMPLE, lex, use_wordplay=False, adversarial=False)
    assert r["reason"] == "intended_fails"
    assert {"group": 2, "word": "BEEF", "votes": 0} in r["failing_cells"]


def test_two_of_three_majority():
    # One dissenting judge per cell does not change the outcome.
    dissent = {("a", "FISH"): {"BASS"}, ("b", "___BALL"): {"SOLE"}}
    r = run(SAMPLE, SAMPLE_LEXICON, dissent=dissent, use_wordplay=False, adversarial=False)
    assert r["verdict"] == "pass"
    fish = next(c for c in r["columns"] if c["name"] == "FISH")
    assert fish["cells"]["BASS"]["votes"] == 2


def test_hidden_group_found_by_adversary_breaks_puzzle():
    # The proposer finds a column that, with SHOE parts, gives a second full split.
    lex = dict(SAMPLE_LEXICON)
    lex["THINGS WITH SOLES"] = {"BASS", "TROUT", "PERCH", "EYELET"}  # contrived: lets EYELET/CARP swap
    lex["FISH"] = {"BASS", "TROUT", "PERCH", "CARP"}
    lex["PARTS OF A SHOE"] = {"SOLE", "HEEL", "TONGUE", "EYELET", "CARP"}
    proposals = [{"connection": "THINGS WITH SOLES", "words": ["BASS", "TROUT", "PERCH", "EYELET"]}]
    r = run(SAMPLE, lex, proposals, use_wordplay=False)
    assert r["n_solutions_closed"] == 1
    assert r["reason"] == "ambiguous_hidden"
    assert r["n_solutions"] == 2


def test_proposals_off_board_or_intended_are_dropped():
    proposals = [
        {"connection": "FISH", "words": ["BASS", "TROUT", "PERCH", "CARP"]},  # intended
        {"connection": "x", "words": ["BASS", "TROUT", "PERCH", "SALMON"]},  # off board
        {"connection": "y", "words": ["BASS", "BASS", "PERCH", "CARP"]},  # duplicate
    ]
    r = run(SAMPLE, SAMPLE_LEXICON, proposals, use_wordplay=False)
    assert r["n_proposals"] == 0 and r["verdict"] == "pass"


def test_invalid_board():
    p = puzzle([("A", ["x", "y", "z", "x"]), ("B", list("abcd")), ("C", list("efgh")), ("D", list("ijkl"))])
    assert run(p, {})["reason"] == "invalid_board"


def test_wordplay_code_check_adds_ticks():
    pytest.importorskip("nltk")
    from conngen.verifier.wordplay import NLTK_DIR

    if not (NLTK_DIR / "corpora").exists():
        pytest.skip("WordNet not downloaded")
    # Judges know nothing about ___BALL; the phrase lookup still ticks FIRE/SNOW/EYE/HAIR.
    lex = {k: v for k, v in SAMPLE_LEXICON.items() if k != "___BALL"}
    r = run(SAMPLE, lex, adversarial=False)
    ball = next(c for c in r["columns"] if c["name"] == "___BALL")
    assert all(ball["cells"][w]["code"] for w in ["FIRE", "SNOW", "EYE", "HAIR"])
    assert r["verdict"] == "pass"


# ---------------------------------------------------------------- judge prompts


def _judge_prompts(p, **cfg):
    backend = FakeBackend(SAMPLE_LEXICON)
    seen = []

    def spy(model, messages, params):
        seen.append(messages[-1]["content"])
        return backend(model, messages, params)

    llm = LLM(config={"models": {}}, cache_path=None, backend=spy)
    verify(p, llm, VerifierConfig(**{**CFG, "adversarial": False, "use_wordplay": False, **cfg}))
    return seen


def test_judges_never_see_group_order():
    # The puzzle's board is deliberately in group order (as raw OCW is).
    p = {**SAMPLE, "board": [w for g in SAMPLE["groups"] for w in g["words"]]}
    group_order = [w for g in SAMPLE["groups"] for w in g["words"]]
    for prompt in _judge_prompts(p):
        listed = [line[2:] for line in prompt.split("Words:")[1].splitlines() if line.startswith("- ")]
        assert sorted(listed) == sorted(group_order)
        assert listed != group_order


def test_anchored_mode_shows_own_group_blind_does_not():
    anchored = _judge_prompts(SAMPLE, judge_mode="anchored")
    first = SAMPLE["groups"][0]
    assert any(", ".join(first["words"]) in u for u in anchored if f'"{first["connection"]}"' in u)
    blind = _judge_prompts(SAMPLE, judge_mode="blind")
    assert not any("setter's four words" in u or "example words" in u for u in blind)


def test_holdout_member_check_never_lists_the_judged_word():
    # Per intended column and judge: one 4-example call (other words) + two half calls (members).
    prompts = _judge_prompts(SAMPLE, member_check="holdout")
    assert len(prompts) == 4 * 3 * 3
    halves = [u for u in prompts if "Two example words" in u]
    assert len(halves) == 4 * 3 * 2
    for g in SAMPLE["groups"]:
        mine = [u for u in halves if f'Connection: "{g["connection"]}"' in u]
        shown = {line.split(": ", 1)[1].rstrip(".") for u in mine for line in u.splitlines() if line.startswith("Two example")}
        assert len(shown) == 2 and all(len(x.split(", ")) == 2 for x in shown)
        assert sorted(w for x in shown for w in x.split(", ")) == sorted(g["words"])


def test_holdout_catches_a_wrong_member_that_deferential_judges_accept():
    # Judges that say yes to whatever the setter lists: shown all four, SYDNEY passes as a
    # capital; judged held-out (shown two OTHER capitals), it is rejected.
    p = puzzle(
        [
            ("Capital cities", ["PARIS", "ROME", "MADRID", "SYDNEY"]),
            ("Planets", ["MARS", "VENUS", "SATURN", "NEPTUNE"]),
            ("Shades of blue", ["NAVY", "TEAL", "COBALT", "AZURE"]),
            ("Chess pieces", ["KING", "QUEEN", "ROOK", "BISHOP"]),
        ],
        "wrong",
    )
    lex = {g["connection"]: set(g["words"]) for g in p["groups"]}
    lex["Capital cities"] = {"PARIS", "ROME", "MADRID"}
    kw = dict(use_wordplay=False, adversarial=False, defer=True)
    assert run(p, lex, member_check="anchored", **kw)["reason"] == "ok"
    r = run(p, lex, member_check="holdout", **kw)
    assert r["reason"] == "intended_fails"
    assert [f["word"] for f in r["failing_cells"]] == ["SYDNEY"]


def test_other_word_needs_unanimous_judges():
    # SOLE fits FISH for all three judges -> ticked (a red herring). One judge doubting it
    # (2 of 3) leaves it out of FISH, while BASS with the same 2 of 3 stays in its own group.
    dissent = {("a", "FISH"): {"SOLE", "BASS"}}
    r = run(SAMPLE, SAMPLE_LEXICON, dissent=dissent, use_wordplay=False, adversarial=False)
    fish = next(c for c in r["columns"] if c["name"] == "FISH")
    assert fish["cells"]["SOLE"]["votes"] == 2 and not fish["cells"]["SOLE"]["ticked"]
    assert fish["cells"]["BASS"]["votes"] == 2 and fish["cells"]["BASS"]["ticked"]
    r = run(SAMPLE, SAMPLE_LEXICON, use_wordplay=False, adversarial=False)
    assert "SOLE" in {h["word"] for h in r["red_herrings"]}


def test_proposed_columns_judged_blind():
    proposals = [{"connection": "BODY PARTS", "words": ["EYE", "HAIR", "HEEL", "TONGUE"]}]
    backend = FakeBackend(SAMPLE_LEXICON, proposals)
    seen = []

    def spy(model, messages, params):
        seen.append(messages[-1]["content"])
        return backend(model, messages, params)

    llm = LLM(config={"models": {}}, cache_path=None, backend=spy)
    verify(SAMPLE, llm, VerifierConfig(**{**CFG, "use_wordplay": False}))
    body = [u for u in seen if 'Connection: "BODY PARTS"' in u]
    assert len(body) == 3 and not any("setter's four words" in u for u in body)


def test_unfair_proposal_is_not_a_hidden_group():
    # "WORDS" fits every board word: judged not a fair category, so it cannot break uniqueness.
    lex = {**SAMPLE_LEXICON, "WORDS": {w for g in SAMPLE["groups"] for w in g["words"]}}
    proposals = [{"connection": "WORDS", "words": ["BASS", "SOLE", "GRIPE", "FIRE"]}]
    r = run(SAMPLE, lex, proposals, unfair={"WORDS"}, use_wordplay=False)
    assert r["verdict"] == "pass"
    col = next(c for c in r["columns"] if c["name"] == "WORDS")
    assert col["fits"] and col["fair"] is False and not col["accepted"] and col["n_fit"] == 16
    # The same catch-all, judged fair, does break it (fairness is the only thing stopping it).
    assert run(SAMPLE, lex, proposals, use_wordplay=False)["reason"] == "ambiguous_hidden"


def test_optional_fit_cap():
    lex = {**SAMPLE_LEXICON, "WORDS": {w for g in SAMPLE["groups"] for w in g["words"]}}
    proposals = [{"connection": "WORDS", "words": ["BASS", "SOLE", "GRIPE", "FIRE"]}]
    r = run(SAMPLE, lex, proposals, use_wordplay=False, max_proposal_fit=5)
    col = next(c for c in r["columns"] if c["name"] == "WORDS")
    assert r["verdict"] == "pass" and col["too_broad"] and "fair" not in col


def test_judges_give_reasons_before_verdicts():
    import json as _json

    from conngen.verifier.judge import judge_once

    seen = {}

    def backend(model, messages, params):
        seen["prompt"] = messages[-1]["content"]
        seen["schema"] = params["json_schema"]
        return _json.dumps({"TONGUE": {"why": "the flap under the laces", "fits": "yes"}, "SNOW": {"why": "no shoe part", "fits": "no"}})

    llm = LLM(config={"models": {}}, cache_path=None, backend=backend)
    out = judge_once(llm, "a", "Parts of a shoe", ["TONGUE", "SNOW"])
    assert out == {"tongue": (True, "the flap under the laces"), "snow": (False, "no shoe part")}
    assert '"why"' in seen["prompt"]
    # "why" is generated before "fits" (property order), so the verdict follows the reason.
    assert list(seen["schema"]["properties"]["TONGUE"]["properties"]) == ["why", "fits"]


def test_failed_judge_calls_make_an_error_not_a_rejection():
    # Jobs 191705/6: a locked cache made judge calls raise, and the missing votes read as "no",
    # failing 90 of 93 walls. A short vote count must instead mark the puzzle for a redo.
    backend = FakeBackend(SAMPLE_LEXICON)

    def flaky(model, messages, params):
        if model == "b":
            raise RuntimeError("database is locked")
        return backend(model, messages, params)

    llm = LLM(config={"models": {}}, cache_path=None, backend=flaky)
    r = verify(SAMPLE, llm, VerifierConfig(**CFG))
    assert r["verdict"] == "error" and r["reason"] == "incomplete" and r["missing_votes"] > 0
    assert run(SAMPLE, SAMPLE_LEXICON)["verdict"] == "pass"
