import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_director import example

from bard.director import direct
from bard.neural_critic import AXES, WIDTH, Listener, predict


def test_inference():
    x = np.zeros((16, 16, 10))
    scores, embedding = predict(x)
    assert tuple(scores) == AXES
    assert all(0 <= value <= 1 for value in scores.values())
    assert len(embedding) == 18
    assert predict(x.copy()) == (scores, embedding)


def test_listener():
    v = [0.6] * WIDTH

    def fit(stars):
        return Listener([dict(stars=stars, vector=v)]).adjustment(v)

    assert -6 <= fit(1) < fit(2) < fit(3) == Listener([]).adjustment(v) == 0 < fit(4) < fit(5) <= 6
    for stars, vector in [(0, v), (6, v), (1, [np.nan] * WIDTH), (3, v[:-1]), (2, [2] * WIDTH)]:
        with pytest.raises(ValueError):
            Listener([dict(stars=stars, vector=vector)])


def test_rated_run(tmp_path):
    args = SimpleNamespace(
        candidates=3,
        out=tmp_path / "blind",
        context=None,
        seed=6,
        feel=0.65,
        swing=58,
        director="balanced",
        personal=None,
        sound=None,
    )
    first = direct(example, args)
    vector = first["finalists"][0]["final"]["neural"]["vector"]
    args.ratings = tmp_path / "private.json"
    args.ratings.write_text(json.dumps({"private_id": dict(vector=vector, stars=1)}))
    args.out = tmp_path / "personal"
    second = direct(example, args)
    assert second["ratings_used"] == 1
    assert any(r["final"]["neural"]["adjustment"] < 0 for r in second["candidates"])
    for path in args.out.rglob("*.json"):
        assert "private" not in path.read_text(encoding="utf8")
