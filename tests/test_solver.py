import json

from conngen.difficulty.features import solver_features
from conngen.llm import LLM
from conngen.puzzle import key
from conngen.solver.player import play
from fakes import SAMPLE


def _remaining(messages):
    prompt = messages[-1]["content"]
    return [l[2:] for l in prompt.split("Remaining words:\n", 1)[1].split("\n\n")[0].splitlines()]


def _llm(backend):
    return LLM(config={"models": {}}, cache_path=None, backend=backend)


def test_oracle_player_wins_and_last_group_is_free():
    group = {key(w): g["words"] for g in SAMPLE["groups"] for w in g["words"]}

    def oracle(model, messages, params):
        rem = _remaining(messages)
        return json.dumps({"connection": "x", "words": [w for w in rem if key(w) in {key(v) for v in group[key(rem[0])]}]})

    r = play(_llm(oracle), "m", SAMPLE)
    assert r["won"] and r["mistakes"] == 0 and r["turns"] == 3
    assert sum(g["auto"] for g in r["groups"]) == 1
    assert all(g.get("connection") == "x" for g in r["log"])


def test_board_order_is_reshuffled_and_hides_solution_order():
    seen = []

    def wrong(model, messages, params):
        rem = _remaining(messages)
        seen.append(rem)
        # one word from each group: always wrong
        picks, used = [], set()
        for w in rem:
            gi = next(i for i, g in enumerate(SAMPLE["groups"]) if key(w) in {key(v) for v in g["words"]})
            if gi not in used:
                used.add(gi)
                picks.append(w)
        return json.dumps({"connection": "x", "words": picks})

    r = play(_llm(wrong), "m", SAMPLE)
    assert not r["won"] and r["mistakes"] == 4 and not r["stuck"]
    assert len({tuple(s) for s in seen}) > 1  # order changes between turns
    assert seen[0] != [w for g in SAMPLE["groups"] for w in g["words"]]


def test_a_player_that_keeps_repeating_gets_stuck_not_looped():
    def same(model, messages, params):
        return json.dumps({"connection": "x", "words": sorted(_remaining(messages))[:4]})

    r = play(_llm(same), "m", SAMPLE)
    assert r["stuck"] and r["mistakes"] == 1


def test_solver_features_ignore_free_groups_and_count_never_as_turn_8():
    def game(model, found, auto, turn):
        gs = [{"group": i, "found": f, "auto": a, "found_turn": t, "in_wrong_guesses": 0} for i, (f, a, t) in enumerate(zip(found, auto, turn))]
        return {"model": model, "groups": gs}

    games = [game("qwen32", [1, 1, 1, 1], [0, 0, 0, 1], [1, 2, 3, None]), game("qwen3b", [0, 0, 0, 0], [0, 0, 0, 0], [None] * 4)]
    f = solver_features(games)
    assert f[0]["solve_qwen32"] == 1.0 and f[3]["solve_qwen32"] == 0.0  # free last group not counted
    assert f[0]["solve_qwen3b"] == 0.0 and f[0]["solve_mean"] == 0.5
    assert f[0]["solve_turn"] == (1 + 8) / 2 and f[3]["solve_turn"] == 8.0
