import json
from types import SimpleNamespace

import numpy as np
import pytest

from bard.core import Note, Track
from bard.hook_learning import HookLearner
from bard.live import Channel
from bard.personal_composer import history


def test_history_window(tmp_path):
    v = dict(vector=[0] * 24, stars=4)
    pair = dict(scope="Full", reason="all", choice=1, a=[0.4] * 8, b=[0.6] * 8)
    args = SimpleNamespace(ratings=tmp_path / "ratings", pairs=tmp_path / "pairs")
    for path, row in [(args.ratings, v), (args.pairs, pair)]:
        path.write_text(json.dumps({i: row for i in range(1100)}))
    assert history(args)[1:] == (1024, 1024)


def test_hook_stream(tmp_path):
    path = tmp_path / "hooks"
    row = dict(genre="dnb", notes=[[0, 61, 4], [8, 65, 4]], vote=1)
    rows = [row, dict(row, genre="techno")] * 300
    path.write_text(json.dumps(rows, indent=2))
    net = HookLearner.load(path, "dnb")
    assert net.count == 256
    assert np.allclose(net.w, HookLearner(rows, "dnb").w)
    path.write_text(" [ ] ")
    assert HookLearner.load(path, "dnb").count == 0
    path.write_text("[" + json.dumps(row) + ",]")
    with pytest.raises(ValueError):
        HookLearner.load(path, "dnb")


def block(**settings):
    track = Track("Lead", [Note(0, 1920, 60, 127)], role="lead")
    channel = Channel(track, 20, 5000, 44100)
    channel.configure(dict(level=85, pan=0, echo=0, **settings))
    rng = np.random.default_rng(2)
    return np.concatenate([channel.block(i * 1024, 1024, rng) for i in range(8)], axis=1)


def test_bypass():
    assert np.array_equal(block(), block(low=0, mid=0, high=0, compression=0))


@pytest.mark.parametrize("field", ["low", "mid", "high", "compression"])
def test_effect(field):
    pytest.importorskip("pedalboard")
    raw = block()
    wet = block(**{field: 100 if field == "compression" else -9})
    assert np.isfinite(wet).all() and not np.allclose(raw, wet)
    if field == "compression":
        assert np.linalg.norm(wet) < np.linalg.norm(raw)
