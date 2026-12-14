"""Code-checked fit-table columns (proposal, "Wordplay columns, checked by code").

A category name is parsed into a `WordplaySpec` when it follows a recognisable
pattern; the matching checker then decides each cell from lexical resources:

  fill-in-the-blank  "___BALL", "Monkey ___", "Hit the __"   phrase lookup
  hidden word        "Hidden animals"                          substring of a class member
  sound-based        "Sound like letters", "Homophones of X"   CMU pronunciations
  anagram            "Anagrams of countries"                   sorted-letter match

Phrase list for fill-in-the-blank (the week-2 decision): WordNet lemmas
(open and closed compounds, e.g. "monkey business", "snowball") plus wordfreq
for closed compounds ("hairball", Zipf >= CLOSED_COMPOUND_ZIPF), plus an
optional extra list at data/lexical/mwe.txt (one phrase per line).

Code checks only ever *add* ticks: the verifier ORs them with the judge vote,
so a missing phrase never rejects a valid group, while a real extra fit (a
second word that also makes "___BALL") is caught even if the judges miss it.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from conngen.puzzle import key, letters

ROOT = Path(__file__).resolve().parents[3]
NLTK_DIR = ROOT / "data" / "lexical" / "nltk"
EXTRA_MWE = ROOT / "data" / "lexical" / "mwe.txt"

CLOSED_COMPOUND_ZIPF = 2.0  # "hairball" is 2.07
CLASS_MEMBER_ZIPF = 3.0  # hidden/anagram/homophone class members must be common words
MIN_HIDDEN_LEN = 3


@dataclass(frozen=True)
class WordplaySpec:
    kind: str  # fill_blank | hidden | homophone | anagram
    template: str | None = None  # fill_blank: lower-case with "{}" for the blank
    cls: str | None = None  # hidden/homophone/anagram: the class phrase ("animals")


_BLANK = re.compile(r"_{2,}|…|\.{3}")
_HIDDEN = re.compile(r"^(?:hidden|contain(?:s|ing)?\s+(?:a\s+|an\s+)?(?:hidden\s+)?)\s*(.+)$")
_SOUND = re.compile(r"^(?:sounds?\s+like|homophones?\s+(?:of|for)|sound-?alikes?\s+(?:of|for))\s+(.+)$")
_ANAGRAM = re.compile(r"^anagrams?\s+(?:of\s+)?(.+)$")


def parse_category(name: str) -> WordplaySpec | None:
    n = key(name)
    if _BLANK.search(n):
        # Collapse "___ " / " ___" spacing into a template; "___ball" keeps no space.
        template = _BLANK.sub("{}", n, count=1)
        if "{}" in template and template.strip() != "{}":
            return WordplaySpec("fill_blank", template=template)
    for kind, rx in (("hidden", _HIDDEN), ("homophone", _SOUND), ("anagram", _ANAGRAM)):
        m = rx.match(n)
        if m:
            return WordplaySpec(kind, cls=m.group(1).strip(" .?!"))
    return None


# ---------------------------------------------------------------- resources


_LOAD_LOCK = threading.RLock()  # NLTK's lazy corpus loader is not thread-safe


@lru_cache(maxsize=1)
def _wordnet():
    with _LOAD_LOCK:
        return _load_wordnet()


def _load_wordnet():
    import nltk

    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    from nltk.corpus import wordnet as wn

    wn.ensure_loaded()
    return wn


def warmup() -> None:
    """Load WordNet, the phrase list, wordfreq and CMU once, before worker threads start."""
    with _LOAD_LOCK:
        phrase_set()
        zipf("the")
        _phones("the")


@lru_cache(maxsize=1)
def phrase_set() -> frozenset[str]:
    wn = _wordnet()
    out = set()
    for lemma in wn.all_lemma_names():
        out.add(lemma.replace("_", " ").lower())
    if EXTRA_MWE.exists():
        out.update(key(line) for line in EXTRA_MWE.read_text(encoding="utf-8").splitlines() if line.strip())
    return frozenset(out)


@lru_cache(maxsize=200_000)
def zipf(word: str) -> float:
    from wordfreq import zipf_frequency

    return zipf_frequency(word, "en")


@lru_cache(maxsize=100_000)
def _phones(word: str) -> tuple[str, ...]:
    import pronouncing

    return tuple(re.sub(r"\d", "", p) for p in pronouncing.phones_for_word(word.lower()))


_NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand million billion"
).split()


_FILLER = {"a", "an", "the", "some", "kinds", "types", "of", "famous", "common"}


@lru_cache(maxsize=512)
def class_members(cls: str) -> frozenset[str]:
    """Members of a class phrase like "animals", "letters", "countries" (lower-case)."""
    c = key(cls)
    if c in ("letters", "letter", "letters of the alphabet"):
        return frozenset("abcdefghijklmnopqrstuvwxyz")
    if c in ("numbers", "number", "numerals"):
        return frozenset(_NUMBER_WORDS)
    wn = _wordnet()
    # Never widen the class: "female animals" must not fall back to "animals"
    # (BEER would then "hide" bee). Only strip filler words; if WordNet has no
    # synset for the exact class, return nothing and leave the cell to the judges.
    words = [w for w in c.split() if w not in _FILLER]
    phrase = "_".join(words)
    if not phrase:
        return frozenset()
    synsets = []
    for cand in (phrase, wn.morphy(phrase, wn.NOUN)):
        if cand:
            synsets = wn.synsets(cand, pos=wn.NOUN)[:3]
            if synsets:
                break
    members = set()
    for s in synsets:
        for h in s.closure(lambda x: x.hyponyms() + x.instance_hyponyms()):
            for lemma in h.lemma_names():
                members.add(lemma.replace("_", " ").lower())
    return frozenset(m for m in members if zipf(m) >= CLASS_MEMBER_ZIPF)


_class_members_unlocked = class_members


@lru_cache(maxsize=512)
def class_members(cls: str) -> frozenset[str]:  # noqa: F811
    # NLTK reads WordNet's data files lazily, and concurrent lookups returned garbled lines
    # ("WordNetError: ... too many values to unpack": 3 of 477 seed puzzles, job 207238).
    with _LOAD_LOCK:
        return _class_members_unlocked(cls)


# ---------------------------------------------------------------- checks


def fits(spec: WordplaySpec, word: str) -> str | None:
    """Evidence string if `word` fits the wordplay category, else None."""
    if spec.kind == "fill_blank":
        return _fill_blank(spec.template or "{}", word)
    if spec.kind == "hidden":
        return _hidden(spec.cls or "", word)
    if spec.kind == "homophone":
        return _homophone(spec.cls or "", word)
    if spec.kind == "anagram":
        return _anagram(spec.cls or "", word)
    return None


def _fill_blank(template: str, word: str) -> str | None:
    w = key(word)
    phrases = phrase_set()
    spaced = " ".join(template.format(w).split())
    candidates = {spaced, spaced.replace(" ", ""), spaced.replace(" ", "-")}
    # "___ball" (no space in the template) should also match "fire ball" / "fire-ball".
    if "{} " not in template and " {}" not in template:
        a, b = template.split("{}")
        candidates |= {f"{a} {w} {b}".strip(), f"{a}-{w}-{b}".strip("-")}
        candidates = {" ".join(c.split()) for c in candidates}
    for c in candidates:
        if c in phrases:
            return f'phrase "{c}"'
        if " " not in c and c.isalpha() and zipf(c) >= CLOSED_COMPOUND_ZIPF:
            return f'word "{c}" (zipf {zipf(c):.1f})'
    return None


def _hidden(cls: str, word: str) -> str | None:
    w = letters(word)
    if " " not in key(word) and w in {letters(m) for m in class_members(cls)}:
        return None  # the word *is* a member, not hiding one
    for m in sorted(class_members(cls), key=len, reverse=True):
        ml = letters(m)
        if len(ml) >= MIN_HIDDEN_LEN and ml in w and ml != w:
            return f'hides "{m}"'
    return None


def _homophone(cls: str, word: str) -> str | None:
    if " " in key(word):
        return None
    wp = set(_phones(word))
    if not wp:
        return None
    for m in class_members(cls):
        if " " in m or m == key(word):
            continue
        if wp & set(_phones(m)):
            return f'sounds like "{m}"'
    return None


def _anagram(cls: str, word: str) -> str | None:
    w = letters(word)
    sw = sorted(w)
    for m in class_members(cls):
        ml = letters(m)
        if ml != w and sorted(ml) == sw:
            return f'anagram of "{m}"'
    return None
