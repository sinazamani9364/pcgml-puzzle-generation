"""Per-group difficulty features and human labels.

Labels (OCW only) come from recorded human play. Groups in each OCW wall are listed in the order
the team found them: group 1 is found whenever any group is, groups 1-2 whenever two are, and
groups 3-4 always together, because the show credits the last group once three are found. So:

    found  0/1, except the 4th group of a fully solved wall (credited for free) -> None
    level  1 found first, 2 found second, 3 found third, 4 not found (None for the free 4th)

Features need only the puzzle and its verifier result, so the same code scores generated puzzles
(no solver ladder: see README "Difficulty model"):

    embedding  MPNet cosine similarity: within the group, vs the rest of the board, vs the
               connection name; and whether a greedy embedding solver (the proposal's rung 0)
               recovers the group
    familiarity  Zipf frequency (min, mean) of the words; multiword share
    verifier   member vote support, red herrings into / out of the group (counts and votes),
               false groups touching it
    category   wordplay spec parsed from the connection name (fill-in-the-blank, hidden word,
               sound, anagram) or a broader wordplay pattern (begins/ends/letters ...)
"""

from __future__ import annotations

import itertools
import re
from typing import Callable

import numpy as np

from conngen.puzzle import key
from conngen.verifier.wordplay import parse_category, zipf

# Broader than parse_category: string-level categories the judges cannot check letter by letter.
_WORDPLAY = re.compile(
    r"\b(begin|start|end|contain|hidden|anagram|homophone|sound|letter|palindrom|missing|vowel|"
    r"backwards|reversed|rhym|minus|removed|change)",
    re.I,
)

FEATURES = [
    "emb_intra",
    "emb_margin",
    "emb_conn",
    "emb_solver_found",
    "zipf_min",
    "zipf_mean",
    "multiword",
    "support_mean",
    "support_min",
    "herrings_in",
    "herrings_in_votes",
    "herrings_out",
    "herrings_out_votes",
    "false_groups",
    "adversarial_ran",
    "type_fill_blank",
    "type_wordplay",
]

Embed = Callable[[list[str]], np.ndarray]  # texts -> L2-normalised rows


def human_labels(wall: dict) -> list[dict]:
    """[{found, level, named}] per group, in the wall's group order (OCW only)."""
    groups = wall["groups"]
    n_found = sum(1 for g in groups if g.get("found"))
    out = []
    for i, g in enumerate(groups):
        pos = g.get("position") or i + 1
        if g.get("found") is None:
            out.append({"found": None, "level": None, "named": g.get("named")})
        elif pos == 4 and n_found == 4:
            out.append({"found": None, "level": None, "named": g.get("named")})  # credited for free
        elif g["found"]:
            out.append({"found": 1, "level": min(pos, 3), "named": g.get("named")})
        else:
            out.append({"found": 0, "level": 4, "named": g.get("named")})
    return out


def greedy_embedding_solve(words: list[str], vecs: np.ndarray) -> list[frozenset[str]]:
    """Rung 0: repeatedly take the 4 remaining words with the highest mean pairwise cosine."""
    sim = vecs @ vecs.T
    left = list(range(len(words)))
    found = []
    while len(left) > 4:
        best = max(itertools.combinations(left, 4), key=lambda c: sum(sim[a, b] for a, b in itertools.combinations(c, 2)))
        found.append(frozenset(key(words[i]) for i in best))
        left = [i for i in left if i not in best]
    found.append(frozenset(key(words[i]) for i in left))
    return found


def _mean_offdiag(m: np.ndarray) -> float:
    n = m.shape[0]
    return float((m.sum() - np.trace(m)) / (n * (n - 1))) if n > 1 else 0.0


def group_features(puzzle: dict, result: dict | None, embed: Embed) -> list[dict]:
    """One feature dict per group of `puzzle`, in group order. `result` is its verifier output."""
    board = list(puzzle["board"])
    vec = dict(zip([key(w) for w in board], embed(board)))
    conn_vecs = embed([g["connection"] for g in puzzle["groups"]])
    board_vecs = np.stack([vec[key(w)] for w in board])
    solved = set(greedy_embedding_solve(board, board_vecs))

    cols = (result or {}).get("columns") or []
    intended = {c["group"]: c for c in cols if c["kind"] == "intended"}
    accepted = [
        {key(w) for w in c.get("proposed_words", [])} for c in cols if c["kind"] == "proposed" and c.get("accepted")
    ]
    adversarial_ran = (result or {}).get("reason") in ("ok", "ambiguous_hidden")

    def support(cell: dict | None) -> float:
        if not cell:
            return float("nan")
        return 1.0 if cell.get("code") else cell["votes"] / max(cell.get("n_judges") or 3, 1)

    feats = []
    for gi, g in enumerate(puzzle["groups"]):
        members = [key(w) for w in g["words"]]
        mset = set(members)
        others = [key(w) for w in board if key(w) not in mset]
        M = np.stack([vec[k] for k in members])
        O = np.stack([vec[k] for k in others])
        intra = _mean_offdiag(M @ M.T)
        z = [zipf(w) for w in g["words"]]

        f = {
            "emb_intra": intra,
            "emb_margin": intra - float((M @ O.T).mean()),
            "emb_conn": float((M @ conn_vecs[gi]).mean()),
            "emb_solver_found": float(frozenset(members) in solved),
            "zipf_min": min(z),
            "zipf_mean": float(np.mean(z)),
            "multiword": float(np.mean([len(w.split()) > 1 for w in g["words"]])),
        }

        own = intended.get(gi)
        if own:
            cells = {key(w): c for w, c in own["cells"].items()}
            sup = [support(cells.get(k)) for k in members]
            non = [cells[k] for k in others if k in cells]
            out_by_word: dict[str, list[dict]] = {}
            for c2 in intended.values():
                if c2 is own:
                    continue
                cc = {key(w): c for w, c in c2["cells"].items()}
                for k in members:
                    if k in cc:
                        out_by_word.setdefault(k, []).append(cc[k])
            f.update(
                support_mean=float(np.nanmean(sup)),
                support_min=float(np.nanmin(sup)),
                herrings_in=float(sum(c.get("ticked", False) for c in non)),
                herrings_in_votes=float(sum(c["votes"] for c in non)),
                herrings_out=float(sum(any(c.get("ticked", False) for c in cs) for cs in out_by_word.values())),
                herrings_out_votes=float(sum(max(c["votes"] for c in cs) for cs in out_by_word.values())),
            )
        else:  # no verifier result (invalid board): leave verifier features missing
            f.update({k: float("nan") for k in ("support_mean", "support_min", "herrings_in", "herrings_in_votes", "herrings_out", "herrings_out_votes")})

        f["false_groups"] = float(sum(1 for a in accepted if a & mset))
        f["adversarial_ran"] = float(adversarial_ran)
        spec = parse_category(g["connection"])
        f["type_fill_blank"] = float(bool(spec and spec.kind == "fill_blank"))
        f["type_wordplay"] = float(bool(spec and spec.kind != "fill_blank") or bool(_WORDPLAY.search(g["connection"])))
        feats.append(f)
    return feats


class MPNetEmbedder:
    """sentence-transformers/all-mpnet-base-v2 with an in-memory cache (texts -> unit vectors)."""

    def __init__(self, name: str = "sentence-transformers/all-mpnet-base-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            vecs = self.model.encode(todo, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            self.cache.update(zip(todo, vecs))
        return np.stack([self.cache[t] for t in texts])


# ---------------------------------------------------------------- solver ladder features

SOLVERS = ["qwen3b", "llama8b", "qwen32"]  # weakest first (configs/models.toml [roles] solvers)
SOLVER_FEATURES = [f"solve_{m}" for m in SOLVERS] + ["solve_mean", "solve_turn", "solve_wrong"]


def solver_features(games: list[dict], n_groups: int = 4, models: list[str] | None = None) -> list[dict]:
    """Per group, from all games played on one puzzle (scripts/run_solver.py results).

    models: the rungs to report (default SOLVERS, the PoC ladder).

    solve_<model>  share of that model's plays in which it guessed the group (the free last
                   group does not count)
    solve_mean     the same over all rungs
    solve_turn     mean guess number at which it was guessed; 8 (one past the last possible
                   scored guess: 4 mistakes + 3 correct) in plays where it was not
    solve_wrong    mean appearances of the group's words in wrong guesses per game
    """
    games = [g for g in games if "groups" in g]
    out = []
    for gi in range(n_groups):
        f: dict = {}
        guessed_all, turns, wrong = [], [], []
        for m in models or SOLVERS:
            gs = [g["groups"][gi] for g in games if g["model"] == m]
            vals = [float(x["found"] and not x["auto"]) for x in gs]
            f[f"solve_{m}"] = float(np.mean(vals)) if vals else float("nan")
            guessed_all += vals
            turns += [x["found_turn"] if x["found"] and not x["auto"] and x["found_turn"] else 8 for x in gs]
            wrong += [x["in_wrong_guesses"] for x in gs]
        f["solve_mean"] = float(np.mean(guessed_all)) if guessed_all else float("nan")
        f["solve_turn"] = float(np.mean(turns)) if turns else float("nan")
        f["solve_wrong"] = float(np.mean(wrong)) if wrong else float("nan")
        out.append(f)
    return out
