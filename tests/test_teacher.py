import json
import random

from conngen.generate.teacher import ask_teacher, prompt, sample_spec, structural_issues
from conngen.llm import LLM


def _groups(words):
    return [{"connection": f"c{i}", "words": words[4 * i : 4 * i + 4]} for i in range(4)]


def test_structural_issues():
    words = [f"word{i}" for i in range(16)]
    assert structural_issues(_groups(words)) == []
    assert "duplicate word" in structural_issues(_groups(words[:15] + ["word0"]))
    assert any("inside" in x for x in structural_issues(_groups(words[:15] + ["word1 ball"])))


def test_teacher_candidate_is_a_verifier_ready_puzzle():
    spec = sample_spec(random.Random(0), ["apple", "river", "castle", "piano"])
    assert len(spec["types"]) == 4 and "Misdirection" in prompt(spec)[1]["content"]
    words = [f"Word{i}" for i in range(16)]
    llm = LLM(config={"models": {}}, cache_path=None,
              backend=lambda m, msgs, p: json.dumps({"plan": "p", "categories": ["a"] * 4, "groups": _groups(words)}))
    c = ask_teacher(llm, "t", spec, sample=0, pid="s-1")
    assert c["issues"] == [] and sorted(c["board"]) == sorted(words) and c["board"] != words
    assert [g["type_requested"] for g in c["groups"]] == spec["types"]
