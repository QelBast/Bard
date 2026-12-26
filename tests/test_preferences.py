import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_director import example

from bard.director import direct
from bard.preferences import Preferences, profiles

A = [0.8, 0.4, 0.3, 0.1, 0.8, 0.6, 0.5, 0.4]
B = [0.2, 0.4, 0.9, 0.7, 0.1, 0.4, 0.3, 0.9]


def pair(**kwargs):
    return dict(dict(a=A, b=B, scope="Drop", choice=1, reason="all"), **kwargs)


def test_orientation_and_ties():
    def score(p):
        return Preferences([p]).score({"Drop": A})[0]

    assert 0 < score(pair()) == score(pair(a=B, b=A, choice=-1)) <= 4
    assert score(pair(choice=-1)) == -score(pair())
    assert score(pair(choice=0)) == score(pair(a=B)) == 0
    assert Preferences([pair(), pair(choice=-1)]).score({"Drop": B})[0] == 0
    assert Preferences([]).score({"Drop": B}) == (0, {})


def test_reason_and_scope():
    model = Preferences([pair(reason="melody")])
    assert model.score({"Full": A}) == (0, {})
    s, e = model.score({"Drop": A})
    assert s > 0 and e["Drop"][2:] == [0] * 6
    assert model.score({"Drop": A[:2] + B[2:]})[0] == s
    assert model.score({"Drop": B})[0] == -s


@pytest.mark.parametrize(
    "bad",
    [
        dict(reason="other"),
        dict(scope="Intro"),
        dict(choice=2),
        dict(a=[1] * 7),
        dict(b=[np.nan] * 8),
    ],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        Preferences([pair(**bad)])


def test_scope_boundary():
    x = np.zeros((12, 16, 10))
    sections = [dict(name="Drop", first_bar=5, bars=8)]
    original = profiles(x, sections)
    x[8:, :, 0] = 60
    changed = profiles(x, sections)
    assert original["Drop"] == changed["Drop"] and original["Full"] != changed["Full"]


def test_pair_run(tmp_path):
    path = tmp_path / "private.json"
    path.write_text(json.dumps({"private_key": pair(reason="melody")}))
    args = SimpleNamespace(
        candidates=3,
        out=tmp_path / "series",
        context=None,
        seed=6,
        feel=0.65,
        swing=58,
        director="balanced",
        personal=None,
        sound=None,
        pairs=path,
    )
    result = direct(example, args)
    assert result["pairs_used"] == 1 and result["ratings_used"] == 0
    for row in result["candidates"]:
        nn = row["final"]["neural"]
        assert nn["adjustment"] == nn["pair_adjustment"] < 0
    for report in args.out.rglob("*.json"):
        assert "private" not in report.read_text(encoding="utf8")
