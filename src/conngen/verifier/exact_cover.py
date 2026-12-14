"""Count complete solutions over a fit table (proposal, "Count solutions").

A solution is a split of the 16 board words into four disjoint groups of four,
where each group sits inside a *different* column's ticked words. Players only
submit groups, never names, so two solutions that differ only in which column
labels a group are the same solution: we count distinct partitions.

Backtracking in the style of Knuth's Algorithm X: always branch on the
uncovered word with the fewest candidate columns.
"""

from __future__ import annotations

from itertools import combinations

Partition = frozenset  # frozenset[frozenset[str]]


def solve(
    words: list[str],
    columns: dict[str, set[str]],
    limit: int = 50,
) -> dict[Partition, dict[frozenset, str]]:
    """Distinct partitions (up to `limit`) -> one witness {group: column} assignment.

    `words` are word keys (must be unique); `columns` maps column name -> ticked keys.
    """
    universe = frozenset(words)
    cols = {c: frozenset(s) & universe for c, s in columns.items()}
    cols = {c: s for c, s in cols.items() if len(s) >= 4}
    found: dict[Partition, dict[frozenset, str]] = {}

    def search(uncovered: frozenset, used: frozenset, groups: tuple) -> None:
        if len(found) >= limit:
            return
        if not uncovered:
            part = frozenset(g for g, _ in groups)
            if part not in found:
                found[part] = {g: c for g, c in groups}
            return
        # MRV: the uncovered word with the fewest usable columns.
        best_w, best_opts = None, None
        for w in uncovered:
            opts = [c for c, s in cols.items() if c not in used and w in s and len(s & uncovered) >= 4]
            if best_opts is None or len(opts) < len(best_opts):
                best_w, best_opts = w, opts
                if not opts:
                    return  # dead end
        for c in best_opts:
            rest = sorted((cols[c] & uncovered) - {best_w})
            for trio in combinations(rest, 3):
                g = frozenset((best_w, *trio))
                # Skip a group already placed via another column order; partitions are sets.
                search(uncovered - g, used | {c}, groups + ((g, c),))

    search(universe, frozenset(), ())
    return found


def swap_words(intended: Partition, alternative: Partition) -> list[str]:
    """Words that moved: each alternative group is matched to the intended group it
    overlaps most, and the words it took from elsewhere are reported
    (orange and lime in the FRUITS/COLORS example)."""
    out = []
    for g in alternative:
        home = max(intended, key=lambda h: (len(g & h), sorted(h)))
        out.extend(g - home)
    return sorted(out)
