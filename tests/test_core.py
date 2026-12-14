import json

import pytest

from conngen.game import Game
from conngen.llm import LLM, parse_json
from fakes import SAMPLE

# ---------------------------------------------------------------- game


def group(i):
    return SAMPLE["groups"][i]["words"]


def test_game_win_with_auto_last_group():
    g = Game(SAMPLE)
    assert g.guess(group(0)).result == "correct"
    assert g.guess(["SOLE", "HEEL", "TONGUE", "EYE"]).result == "one away"
    assert g.guess(group(1)).result == "correct"
    assert g.guess(group(2)).result == "correct"
    assert g.over and g.won and g.auto_credited == 3 and g.mistakes == 1
    s = g.summary()
    assert [x["found"] for x in s["groups"]] == [True, True, True, True]
    assert s["groups"][3]["auto"] and s["groups"][3]["found_turn"] is None
    assert s["groups"][1]["in_wrong_guesses"] == 1 and s["groups"][3]["in_wrong_guesses"] == 1


def test_game_repeat_and_invalid_are_free():
    g = Game(SAMPLE)
    bad = ["BASS", "SOLE", "GRIPE", "FIRE"]
    assert g.guess(bad).result == "wrong"
    assert g.guess([w.lower() for w in bad]).result == "repeat"
    assert g.guess(["BASS", "SOLE", "GRIPE"]).result == "invalid"
    assert g.guess(["BASS", "SOLE", "GRIPE", "SALMON"]).result == "invalid"
    assert g.mistakes == 1


def test_game_loss():
    g = Game(SAMPLE)
    for combo in (["BASS", "SOLE", "GRIPE", "FIRE"], ["TROUT", "HEEL", "MOAN", "SNOW"],
                  ["PERCH", "TONGUE", "WHINE", "EYE"], ["CARP", "EYELET", "BEEF", "HAIR"]):
        g.guess(combo)
    assert g.over and not g.won and g.mistakes == 4
    with pytest.raises(RuntimeError):
        g.guess(group(0))


# ---------------------------------------------------------------- llm client


def test_cache_and_sample_ids(tmp_path):
    calls = []

    def backend(model, messages, params):
        calls.append(params["seed"])
        return json.dumps({"n": len(calls)})

    llm = LLM(config={"models": {}}, cache_path=tmp_path / "c.sqlite", backend=backend)
    msgs = [{"role": "user", "content": "hi"}]
    a = llm.chat("m", msgs, temperature=0.8, sample=0)
    b = llm.chat("m", msgs, temperature=0.8, sample=0)
    c = llm.chat("m", msgs, temperature=0.8, sample=1)
    assert a == b != c and len(calls) == 2 and calls[0] != calls[1]
    # Persistent across instances.
    llm2 = LLM(config={"models": {}}, cache_path=tmp_path / "c.sqlite", backend=backend)
    assert llm2.chat("m", msgs, temperature=0.8, sample=0) == a and len(calls) == 2


def test_chat_json_retries_on_garbage():
    outs = iter(["not json at all", '{"ok": true}'])
    llm = LLM(config={"models": {}}, cache_path=None, backend=lambda *a: next(outs))
    assert llm.chat_json("m", [{"role": "user", "content": "x"}], json_schema={}) == {"ok": True}


def test_chat_json_resamples_non_object_answers():
    # A bare number is valid JSON but not an answer (bad rows from the recovered cache, jobs 191975/6).
    outs = iter(["2851", '{"ok": true}'])
    llm = LLM(config={"models": {}}, cache_path=None, backend=lambda *a: next(outs))
    assert llm.chat_json("m", [{"role": "user", "content": "x"}], json_schema={}) == {"ok": True}


def test_parse_json_tolerant():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    assert parse_json("nope") is None
