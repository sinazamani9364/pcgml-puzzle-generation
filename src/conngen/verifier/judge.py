"""Judge panel: three open models from different families vote on fit-table cells.

One request per (column, judge): the judge sees the connection and all 16
board words and answers yes/no for each word independently. Guided JSON
decoding forces an answer for every word. Temperature 0.
"""

from __future__ import annotations

import logging

from conngen.llm import LLM
from conngen.puzzle import key

log = logging.getLogger("conngen.verifier.judge")

JUDGE_SYSTEM = (
    "You are a careful, knowledgeable judge for word-grouping puzzles like the NYT Connections "
    "game and the Only Connect connecting wall. You decide whether individual words fit a stated "
    "connection."
)

JUDGE_TEMPLATE = """Connection: "{connection}"
{examples}
For EACH word below, decide whether it fits this connection the way a puzzle setter would intend it.
Count any reading that a fair-minded solver would accept once told the connection, including:
- other meanings of the word (BASS as a fish, CARP as "to complain"),
- fill-in-the-blank phrases (for "___BALL": FIRE gives "fireball"),
- wordplay the connection names (hidden words, sounds-like, anagrams),
- proper names (people, places, brands, titles).
Answer "no" for stretches that a solver would dispute.

Judge every word on its own merits. Do NOT try to pick exactly four: any number of words may fit, including none or more than four.

Words:
{words}

Return a JSON object mapping each word, spelled exactly as listed, to "yes" or "no"."""

# Anchored mode: puzzle connections are terse ("Houses" = "___ HOUSE"), so judges
# see the setter's four words as a definition by example. They may still reject them.
EXAMPLES_TEMPLATE = """The setter's four words for this connection are: {examples}.
Use them to understand what the connection means; labels are often terse (e.g. "Houses" may mean
"___ HOUSE", "Crabs" may mean "___ CRAB"). The setter can be wrong, so judge their words too, and
accept any other word that fits the connection in the same sense.
"""


# Held-out member check: a word in the setter's group is judged with only the OTHER half of
# the group as examples, never listed as the setter's own choice. Shown all four, two of three
# judges accepted SYDNEY as a capital city (control job 176836); two examples still convey a
# terse label's sense ("Somerset, Opera" -> "___ HOUSE").
HOLDOUT_TEMPLATE = """Two example words that fit this connection: {examples}.
Use them to understand what the connection means; labels are often terse (e.g. "Houses" may mean
"___ HOUSE", "Crabs" may mean "___ CRAB"). Accept a word only if it fits the connection in the same sense.
"""

# Fairness of a proposed hidden group. Board fit counts cannot tell a broad but real category
# ("Colours" on a colour-heavy board) from a meaningless one ("Words that can be surnames").
FAIR_TEMPLATE = """A puzzle tester claims these four words form a group: {words}.
The claimed link is: "{connection}".

In a word-grouping puzzle like NYT Connections or the Only Connect wall, would this be a fair group:
a specific link that solvers would accept as a real category once it is revealed?
- Fair: specific categories, e.g. "Colours", "Card games", "___BALL", "Shakespeare characters",
  "Hidden animals".
- Not fair: links so loose they fit most words, e.g. "Words that can be surnames", "Things found
  in a kitchen", "Things associated with water", "Nouns", "Words containing vowels".
Also answer "no" if the four words do not actually share the link.

Return JSON: {{"fair": "yes" or "no"}}"""

FAIR_SCHEMA = {
    "type": "object",
    "properties": {"fair": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["fair"],
    "additionalProperties": False,
}


def judge_fair(llm: LLM, model: str, connection: str, words: list[str]) -> bool | None:
    """Is `connection` a fair, specific category for these four words? None if the model failed."""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": FAIR_TEMPLATE.format(connection=connection, words=", ".join(words))},
    ]
    try:
        out = llm.chat_json(model, messages, json_schema=FAIR_SCHEMA, temperature=0.0, max_tokens=20)
    except Exception as e:  # noqa: BLE001
        log.warning("judge %s failed fairness of %r: %s", model, connection, e)
        return None
    if not isinstance(out, dict) or "fair" not in out:
        return None
    return str(out["fair"]).strip().lower().startswith("y")


# Reasons: each word gets a short "why" BEFORE its yes/no (schema property order is generation
# order). With bare yes/no, judges' answers were unstable: given "Sole, Eyelet" as examples, 2 of 3
# said TONGUE is not a part of a shoe, and given "Heel, Tongue" they said it is (job 176945).
REASONS_INSTRUCTION = (
    'Return a JSON object mapping each word, spelled exactly as listed, to {"why": "...", "fits": "yes" or "no"}. '
    'In "why", first say in at most 12 words how the word could fit the connection (the phrase, meaning, '
    "or fact), or why it cannot; then give the verdict."
)
BARE_INSTRUCTION = 'Return a JSON object mapping each word, spelled exactly as listed, to "yes" or "no".'


def _schema(words: list[str], reasons: bool = False) -> dict:
    if reasons:
        value = {
            "type": "object",
            "properties": {"why": {"type": "string"}, "fits": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["why", "fits"],
            "additionalProperties": False,
        }
    else:
        value = {"type": "string", "enum": ["yes", "no"]}
    return {"type": "object", "properties": {w: value for w in words}, "required": list(words), "additionalProperties": False}


def _answer(v) -> tuple[bool, str | None]:
    """A judge's value for one word: "yes"/"no" or {"why", "fits"}."""
    if isinstance(v, dict):
        return str(v.get("fits", "")).strip().lower().startswith("y"), (str(v.get("why", "")).strip() or None)
    return str(v).strip().lower().startswith("y"), None


def judge_once(
    llm: LLM,
    model: str,
    connection: str,
    words: list[str],
    examples: list[str] | None = None,
    holdout: bool = False,
    reasons: bool = True,
) -> dict[str, tuple[bool, str | None]] | None:
    """One judge's (yes/no, why) per word key; None if the model failed.

    `words` should already be in a shuffled order: models read group-ordered lists as blocks.
    `examples` are shown as the setter's group, or with `holdout` as two neutral examples.
    """
    uniq = list(dict.fromkeys(words))
    template = HOLDOUT_TEMPLATE if holdout else EXAMPLES_TEMPLATE
    ex = template.format(examples=", ".join(examples)) if examples else ""
    prompt = JUDGE_TEMPLATE.format(connection=connection, examples=ex, words="\n".join(f"- {w}" for w in uniq))
    if reasons:
        prompt = prompt.replace(BARE_INSTRUCTION, REASONS_INSTRUCTION)
    messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}]
    budget = (70 if reasons else 40) * len(uniq) + 100
    try:
        out = llm.chat_json(model, messages, json_schema=_schema(uniq, reasons), temperature=0.0, max_tokens=budget)
    except Exception as e:  # noqa: BLE001 - a dead judge should not kill the run
        log.warning("judge %s failed on %r: %s", model, connection, e)
        return None
    if not isinstance(out, dict):
        log.warning("judge %s gave a non-object answer on %r: %r", model, connection, out)
        return None
    norm = {key(k): _answer(v) for k, v in out.items()}
    missing = [w for w in uniq if key(w) not in norm]
    if missing:
        log.warning("judge %s skipped %d words for %r", model, len(missing), connection)
    return {key(w): norm.get(key(w), (False, None)) for w in uniq}


def vote_column(
    llm: LLM,
    judges: list[str],
    connection: str,
    words: list[str],
    examples: list[str] | None = None,
    holdout: bool = False,
    reasons: bool = True,
) -> dict[str, dict]:
    """{word key: {"votes", "n_judges", "by_model": {model: bool}, "why": {model: str}}}."""
    results = llm.map(
        lambda m: (m, judge_once(llm, m, connection, words, examples, holdout, reasons)),
        judges,
        max_workers=len(judges),
    )
    cells: dict[str, dict] = {}
    for w in words:
        k = key(w)
        by_model = {m: r[k][0] for m, r in results if r is not None}
        why = {m: r[k][1] for m, r in results if r is not None and r[k][1]}
        cells[k] = {"votes": sum(by_model.values()), "n_judges": len(by_model), "by_model": by_model, "why": why}
    return cells
