import pytest

from conngen.verifier.wordplay import NLTK_DIR, WordplaySpec, class_members, fits, parse_category

if not (NLTK_DIR / "corpora").exists():
    pytest.skip("WordNet not downloaded (python -c 'import nltk; nltk.download(\"wordnet\", ...)')", allow_module_level=True)


@pytest.mark.parametrize(
    "name,spec",
    [
        ("___BALL", WordplaySpec("fill_blank", template="{}ball")),
        ("Monkey ___", WordplaySpec("fill_blank", template="monkey {}")),
        ("Hidden animals", WordplaySpec("hidden", cls="animals")),
        ("Sound like letters", WordplaySpec("homophone", cls="letters")),
        ("Anagrams of countries", WordplaySpec("anagram", cls="countries")),
        ("Fish", None),
        ("Famous Mels", None),
    ],
)
def test_parse_category(name, spec):
    assert parse_category(name) == spec


def test_fill_blank():
    s = parse_category("___BALL")
    assert all(fits(s, w) for w in ["FIRE", "SNOW", "EYE", "HAIR"])
    assert not fits(s, "SOLE")
    assert fits(parse_category("Monkey ___"), "Wrench")  # a real red herring in wall 882c


def test_hidden_homophone_anagram():
    assert fits(parse_category("Hidden animals"), "SCATTER")
    assert not fits(parse_category("Hidden animals"), "TABLE")
    assert fits(parse_category("Sound like letters"), "SEA")
    assert not fits(parse_category("Sound like letters"), "FISH")
    assert fits(parse_category("Anagrams of countries"), "PURE")  # Peru
    assert not fits(parse_category("Anagrams of countries"), "NEPAL")  # is one, not an anagram of one


def test_class_is_never_widened():
    # "female animals" is not a WordNet class; falling back to "animals" let BEER "hide" bee
    # and faked an ambiguity in wall fc86. Unknown classes leave the cell to the judges.
    assert class_members("female animals") == frozenset()
    assert not fits(parse_category("Contain female animals"), "Beer")
