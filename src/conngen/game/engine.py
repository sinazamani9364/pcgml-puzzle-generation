"""Connections rules, shared by the solver ladder and (mirrored in JS) the viewer/playtest.

Rules (proposal, "Protocol"): submit one group of four at a time; a guess with
three of four words from one group is "one away"; four mistakes end the game.
Once three groups are found the last one is forced and credited automatically.
Repeating an earlier guess is rejected without costing a mistake.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from conngen.puzzle import key

MAX_MISTAKES = 4


@dataclass
class Guess:
    words: list[str]  # board spellings as submitted
    result: str  # "correct" | "one away" | "wrong" | "invalid" | "repeat"
    group: int | None = None  # index of the solved group when correct
    turn: int = 0  # 1-based count of scored guesses (correct + mistakes)
    connection: str | None = None  # the link a solver named for this guess (LLM players)


@dataclass
class Game:
    puzzle: dict
    solved: list[int] = field(default_factory=list)  # group indices in the order found
    auto_credited: int | None = None  # group credited without a guess
    mistakes: int = 0
    log: list[Guess] = field(default_factory=list)

    def __post_init__(self):
        self._group_of: dict[str, int] = {}
        for gi, g in enumerate(self.puzzle["groups"]):
            for w in g["words"]:
                self._group_of[key(w)] = gi
        self._seen: set[frozenset[str]] = set()

    # ------------------------------------------------------------ state

    @property
    def over(self) -> bool:
        return len(self.solved) == 4 or self.mistakes >= MAX_MISTAKES

    @property
    def won(self) -> bool:
        return len(self.solved) == 4

    def remaining_words(self) -> list[str]:
        """Board words not yet in a solved group, in board order."""
        done = set(self.solved)
        return [w for w in self.puzzle["board"] if self._group_of[key(w)] not in done]

    def turns(self) -> int:
        return sum(1 for g in self.log if g.result in ("correct", "one away", "wrong"))

    # ------------------------------------------------------------ play

    def guess(self, words: list[str]) -> Guess:
        if self.over:
            raise RuntimeError("game is over")
        keys = [key(w) for w in words]
        remaining = {key(w) for w in self.remaining_words()}
        if len(keys) != 4 or len(set(keys)) != 4 or not set(keys) <= remaining:
            g = Guess(list(words), "invalid")
            self.log.append(g)
            return g
        fs = frozenset(keys)
        if fs in self._seen:
            g = Guess(list(words), "repeat")
            self.log.append(g)
            return g
        self._seen.add(fs)

        groups = [self._group_of[k] for k in keys]
        best = max(groups.count(x) for x in set(groups))
        if best == 4:
            self.solved.append(groups[0])
            g = Guess(list(words), "correct", group=groups[0], turn=self.turns() + 1)
        else:
            self.mistakes += 1
            g = Guess(list(words), "one away" if best == 3 else "wrong", turn=self.turns() + 1)
        self.log.append(g)

        if len(self.solved) == 3 and self.mistakes < MAX_MISTAKES:
            last = next(i for i in range(4) if i not in self.solved)
            self.solved.append(last)
            self.auto_credited = last
        return g

    def summary(self) -> dict:
        """Per-group outcome for the difficulty model's solver features."""
        per_group = []
        for gi, grp in enumerate(self.puzzle["groups"]):
            gkeys = {key(w) for w in grp["words"]}
            found_turn = next((g.turn for g in self.log if g.result == "correct" and g.group == gi), None)
            per_group.append(
                {
                    "group": gi,
                    "found": gi in self.solved,
                    "auto": self.auto_credited == gi,
                    "found_turn": found_turn,
                    # wrong guesses containing any of this group's words
                    "in_wrong_guesses": sum(
                        1 for g in self.log if g.result in ("wrong", "one away") and gkeys & {key(w) for w in g.words}
                    ),
                }
            )
        return {
            "won": self.won,
            "mistakes": self.mistakes,
            "turns": self.turns(),
            "groups": per_group,
            "log": [g.__dict__ for g in self.log],
        }
