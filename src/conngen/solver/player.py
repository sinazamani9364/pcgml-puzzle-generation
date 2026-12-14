"""LLM player for the solver ladder: plays a puzzle under Connections rules (conngen.game.engine).

Each turn is one stateless prompt with the remaining words (reshuffled every turn), the groups
already found and every earlier guess with its feedback. The model writes short notes (candidate
groups, words that fit several), names the link, then gives four words; guided JSON restricts the
words to the remaining board. A malformed or repeated guess costs nothing: it is added to the
prompt as "not allowed" and the model asked again (up to MAX_RETRIES), then the game ends "stuck".

    play(llm, "qwen32", puzzle, play_id=0) -> Game.summary() + {"model", "play", "stuck"}

Per-group outcomes (found, auto-credited, turn found, appearances in wrong guesses) feed the
difficulty model's solver features (scripts/train_difficulty.py).
"""

from __future__ import annotations

import logging
import random

from conngen.game.engine import MAX_MISTAKES, Game
from conngen.llm import LLM

log = logging.getLogger("conngen.solver")

MAX_RETRIES = 3  # resamples per turn after an invalid or repeated guess
TEMPERATURE = 0.7  # proposal protocol: three plays per model at temperature 0.7
MAX_TOKENS = 300
# Llama-3.1-70B: under guided JSON it looped on whitespace after its notes until max_tokens (smoke
# jobs 330711, 331070); its server now runs with disable_any_whitespace (configs/models.toml).
# 600 also gives its calls new cache keys, so the cached looping outputs (at 300 and 900) are not
# served again. Other rungs keep 300 so their protocol (and cache) is unchanged.
MAX_TOKENS_BY_MODEL = {"llama70": 600}

SYSTEM = "You are an expert player of word-grouping puzzles like the NYT's Connections and Only Connect's Connecting Wall."

TEMPLATE = """The board hides groups of four words that share a connection. Each word belongs to exactly one group.
Some words are red herrings that seem to fit more than one group.

Submit one group of four words at a time. "One away" means three of the four are from the same group.
A wrong guess costs one of your {max_mistakes} lives; you have {lives} left.
Never submit a set of four you have already tried: the same words in another order are the same guess.
{found}{history}
Remaining words:
{words}

In "notes", think briefly (under 40 words): which groups do you see, and which words could fit
more than one of them? Then name the connection you are most sure of and give exactly four of the
remaining words.{rejected}"""


def _schema(words: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "notes": {"type": "string"},
            "connection": {"type": "string"},
            "words": {"type": "array", "items": {"type": "string", "enum": words}, "minItems": 4, "maxItems": 4},
        },
        "required": ["notes", "connection", "words"],
        "additionalProperties": False,
    }


def _prompt(game: Game, words: list[str], rejected: list[list[str]] = ()) -> str:
    found = ""
    if game.solved:
        found = "\nGroups already found:\n" + "\n".join(
            f"- {', '.join(game.puzzle['groups'][gi]['words'])}" for gi in game.solved
        ) + "\n"
    tried = [g for g in game.log if g.result in ("one away", "wrong")]
    history = ""
    if tried:
        history = "\nYour earlier guesses that were not correct:\n" + "\n".join(
            f"- {', '.join(g.words)}: {g.result}" for g in tried
        ) + "\n"
    return TEMPLATE.format(
        max_mistakes=MAX_MISTAKES,
        lives=MAX_MISTAKES - game.mistakes,
        found=found,
        history=history,
        words="\n".join(f"- {w}" for w in words),
        rejected="".join(f"\nNot allowed, already tried: {', '.join(r)}. Choose a different set." for r in rejected),
    )


def play(llm: LLM, model: str, puzzle: dict, play_id: int = 0, temperature: float = TEMPERATURE) -> dict:
    """Play one game; raises if the model server fails (the caller records an error and redoes it)."""
    game = Game(puzzle)
    stuck = False
    turn = 0
    while not game.over:
        turn += 1
        words = game.remaining_words()
        random.Random(f"order:{puzzle.get('id')}:{play_id}:{turn}").shuffle(words)
        rejected: list[list[str]] = []
        for retry in range(MAX_RETRIES + 1):
            # A rejected guess goes back into the prompt: resampling the same prompt at 0.7 mostly
            # returned the same four words again (smoke job 199870: 43% of qwen32 games stuck).
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _prompt(game, words, rejected)}]
            out = llm.chat_json(
                model,
                messages,
                json_schema=_schema(words),
                temperature=temperature,
                max_tokens=MAX_TOKENS_BY_MODEL.get(model, MAX_TOKENS),
                sample=play_id * 100 + retry,
            )
            guess = out.get("words") if isinstance(out.get("words"), list) else []
            g = game.guess([str(w) for w in guess])
            if g.result not in ("invalid", "repeat"):
                g.connection = str(out.get("connection", ""))[:200]
                break
            rejected.append([str(w) for w in guess])
        else:
            stuck = True  # kept repeating or giving malformed groups: end the game here
            break
    return {"model": model, "play": play_id, "stuck": stuck, **game.summary()}
