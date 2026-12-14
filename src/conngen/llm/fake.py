"""Rule-based stand-in for the vLLM servers (tests and --dry-run).

Judges answer from a lexicon {connection: {words that fit}}; the proposer
returns a fixed list of groups. Requests are recognised by their prompts, so
this must stay in sync with the judge/proposer templates.
"""

from __future__ import annotations

import json
import re

from conngen.puzzle import key

_CONN = re.compile(r'^Connection: "(.*)"$', re.M)
_WORD = re.compile(r"^- (.+)$", re.M)


class FakeBackend:
    def __init__(
        self,
        lexicon: dict[str, set[str]],
        proposals: list[dict] | None = None,
        dissent: dict | None = None,
        unfair: set[str] | None = None,
        defer: bool = False,
    ):
        # Union, not overwrite: OCW reuses connection names across walls with different words.
        self.lexicon: dict[str, set[str]] = {}
        for c, ws in lexicon.items():
            self.lexicon.setdefault(key(c), set()).update(key(w) for w in ws)
        self.proposals = proposals or []
        # dissent[(model, connection)] = words whose answer that model flips
        self.dissent = {(m, key(c)): {key(w) for w in ws} for (m, c), ws in (dissent or {}).items()}
        self.unfair = {key(c) for c in unfair or ()}  # proposal names judged not a fair category
        # defer: judges also say yes to any word shown to them as an example (models defer to
        # the setter's list; see judge.HOLDOUT_TEMPLATE).
        self.defer = defer
        self.calls: list[tuple[str, str]] = []

    @classmethod
    def from_puzzles(cls, puzzles: list[dict]) -> "FakeBackend":
        """Judges that accept exactly the intended members: every clean puzzle passes."""
        lex: dict[str, set[str]] = {}
        for p in puzzles:
            for g in p["groups"]:
                lex.setdefault(g["connection"], set()).update(g["words"])
        return cls(lex)

    def __call__(self, model: str, messages: list[dict], params: dict) -> str:
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "puzzle tester" in system:
            self.calls.append((model, "propose"))
            return json.dumps({"groups": self.proposals})
        if '"fair"' in user and "Words:" not in user:  # fairness of a proposed group
            m = re.search(r'The claimed link is: "(.*)"', user)
            name = key(m.group(1)) if m else ""
            self.calls.append((model, "fair"))
            return json.dumps({"fair": "no" if name in self.unfair else "yes"})
        conn = key(_CONN.search(user).group(1))
        self.calls.append((model, conn))
        fit = self.lexicon.get(conn, set())
        flip = self.dissent.get((model, conn), set())
        words = _WORD.findall(user.split("Words:")[1])
        shown = set()
        if self.defer:
            m = re.search(r"(?:for this connection are|fit this connection): (.*)\.$", user, re.M)
            shown = {key(x) for x in m.group(1).split(", ")} if m else set()
        return json.dumps(
            {w: "yes" if ((key(w) in fit) != (key(w) in flip)) or key(w) in shown else "no" for w in words}
        )
