import json

import pytest

from bard.hook_learning import HookLearner, features, harmonize, validate

A = [[0, 72, 6], [8, 76, 4], [32, 79, 8], [48, 72, 12]]
B = [[0, 72, 2], [2, 74, 2], [4, 79, 2], [6, 76, 2], [10, 72, 3], [32, 74, 4], [49, 77, 4]]


def learned(rows, genre="techno"):
    scores = [dict(notes=n, total=0.5) for n in [A, B]]
    HookLearner(rows, genre).apply(scores)
    return [s["total"] for s in scores]


def test_pair_and_genre():
    row = dict(genre="techno", notes=A, other=B, vote=1)
    a, b = learned([row])
    assert a > 0.5 > b
    assert learned([row], "dnb") == [0.5, 0.5]
    assert learned([row]) == [a, b]
    assert learned([dict(row, notes=B, other=A)]) == [b, a]
    assert learned([dict(row, vote=-1)])[0] < 0.5
    assert (features(A) == features([[t, p - 12, n] for t, p, n in A])).all()


def test_single_rating(tmp_path):
    path = tmp_path / "votes.json"
    for vote in [1, -1]:
        row = dict(genre="techno", notes=A, vote=vote)
        path.write_text(json.dumps([row]))
        net = HookLearner.load(path, "techno")
        scores = [dict(notes=A, total=0.5)]
        net.apply(scores)
        assert scores[0]["adjustment"] * vote > 0


@pytest.mark.parametrize(
    "notes", [[], [[0, 70, 65]], [[1, 75, 4], [2, 70, 4]], [[0, 70, 0]], [[0, False, 4]]]
)
def test_invalid(notes):
    with pytest.raises(ValueError):
        validate(notes)


def test_chord_support():
    chords = {"Verse": [[0, 4, 7]] * 4}
    harmonize(chords, [[0, 69, 12], [16, 74, 8]], 0, "major")
    assert 9 in chords["Verse"][0] and 2 in chords["Verse"][1]
    assert chords["Verse"][2] == [0, 4, 7]
