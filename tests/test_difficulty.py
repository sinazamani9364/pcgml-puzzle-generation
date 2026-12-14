import numpy as np

from conngen.difficulty.features import greedy_embedding_solve, group_features, human_labels
from conngen.difficulty.model import fit, set_tier_cuts
from fakes import SAMPLE


def _wall(found):
    return {"groups": [{"position": i + 1, "found": f, "named": 1} for i, f in enumerate(found)]}


def test_labels_follow_solve_order_and_drop_the_free_last_group():
    assert [l["level"] for l in human_labels(_wall([1, 1, 1, 1]))] == [1, 2, 3, None]
    assert [l["found"] for l in human_labels(_wall([1, 1, 1, 1]))] == [1, 1, 1, None]
    assert [l["level"] for l in human_labels(_wall([1, 1, 0, 0]))] == [1, 2, 4, 4]
    assert [l["found"] for l in human_labels(_wall([0, 0, 0, 0]))] == [0, 0, 0, 0]


def _toy_embed(puzzle):
    # Words of group g point along axis g (plus a little noise), so groups are embedding-separable.
    rng = np.random.default_rng(0)
    axis = {w: gi for gi, g in enumerate(puzzle["groups"]) for w in g["words"]}

    def embed(texts):
        out = []
        for t in texts:
            v = rng.normal(0, 0.05, 8)
            v[axis.get(t, 4 + len(t) % 4)] += 1
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    return embed


def test_greedy_embedding_solver_recovers_separable_groups():
    embed = _toy_embed(SAMPLE)
    found = greedy_embedding_solve(SAMPLE["board"], embed(SAMPLE["board"]))
    assert {frozenset(w.casefold() for w in g["words"]) for g in SAMPLE["groups"]} == set(found)


def test_features_without_verifier_result_and_model_round_trip(tmp_path):
    feats = group_features(SAMPLE, None, _toy_embed(SAMPLE))
    assert len(feats) == 4 and all(f["emb_solver_found"] == 1.0 for f in feats)
    assert np.isnan(feats[0]["support_mean"])  # verifier features missing, imputed by the model
    rows = [{"x": float(i), "z": float("nan")} for i in range(40)]
    y = [int(i >= 20) for i in range(40)]
    m = fit(rows, y, ["x", "z"])
    set_tier_cuts(m, rows)
    p = m.predict(rows)
    assert p[-1] > p[0] and m.tier(p[-1]) == 1 and m.tier(p[0]) == 4
    m.save(tmp_path / "m.json")
    assert np.allclose(type(m).load(tmp_path / "m.json").predict(rows), p)


def test_ladder_tier_is_first_rung_that_finds_the_group():
    from conngen.difficulty.ladder import ladder_tier

    f = lambda a, b, c: {"solve_qwen3b": a, "solve_llama8b": b, "solve_qwen32": c}  # noqa: E731
    assert ladder_tier(f(1 / 3, 1.0, 1.0)) == 1
    assert ladder_tier(f(0.0, 1 / 3, 0.0)) == 2  # a weaker rung counts even if a stronger one missed
    assert ladder_tier(f(0.0, 0.0, 2 / 3)) == 3
    assert ladder_tier(f(0.0, 0.0, 0.0)) == 4
    assert ladder_tier(f(0.0, float("nan"), 1.0)) is None
    assert ladder_tier({"solve_qwen3b": 0.0}) is None


def test_read_jsonl_skips_only_a_half_written_last_line(tmp_path):
    import pytest

    from conngen.sets import read_jsonl
    from conngen.stats import auc, spearman

    p = tmp_path / "r.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": ')
    assert read_jsonl(p) == [{"a": 1}, {"a": 2}]
    p.write_text('{"a": 1}\n{"a": \n{"a": 3}\n')
    with pytest.raises(Exception):
        read_jsonl(p)
    assert abs(spearman([1, 2, 3, 4], [1, 2, 2, 4]) - 0.9486832980505138) < 1e-12
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
