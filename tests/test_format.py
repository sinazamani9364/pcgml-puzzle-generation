from conngen.generate.format import formattable, parse_input, parse_output, puzzle_to_output, spec_to_input

GROUPS = [
    {"connection": "Fish", "words": ["bass", "trout", "perch", "carp"]},
    {"connection": "Parts of a shoe", "words": ["sole", "heel", "tongue", "eyelet"]},
    {"connection": "Ways to complain", "words": ["gripe", "moan", "whine", "beef"]},
    {"connection": "___ball", "words": ["fire", "snow", "eye", "hair"]},
]


def test_round_trip_and_input():
    out = parse_output(puzzle_to_output(GROUPS))
    assert [g["words"] for g in out] == [g["words"] for g in GROUPS]
    assert [g["connection"] for g in out] == ["FISH", "PARTS OF A SHOE", "WAYS TO COMPLAIN", "___BALL"]
    assert parse_input(spec_to_input([1, 2, 2, 4], "high")) == ([1, 2, 2, 4], "high")


def test_parse_tolerates_think_block_and_rejects_incomplete():
    text = "<think>\nhmm\n</think>\n\n" + puzzle_to_output(GROUPS)
    assert parse_output(text) is not None
    assert parse_output("\n".join(puzzle_to_output(GROUPS).splitlines()[:-1])) is None  # a group missing
    assert parse_output(puzzle_to_output(GROUPS).replace("carp", "carp, pike")) is None  # five words
    assert not formattable([{"connection": "a | b", "words": ["x"] * 4}])
